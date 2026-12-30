#include <stdatomic.h>
#include <dlfcn.h>
#import <Cocoa/Cocoa.h>
#import <ColorSync/ColorSync.h>
#import <CoreFoundation/CFRunLoop.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#include "objc/objc-runtime.h"
#include <bootstrap.h>
#include <mach/mach_port.h>
#include <dispatch/dispatch.h>
#include <notify.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define WINEMETAL_API
#include "../winemetal_thunks.h"

/* FineWine: per-prefix MTLBinaryArchive cache for DXMT (Direct3D 10/11).
 *
 * Mirrors KosmicKrisp patch 0036: when FW_DXMT_PIPELINE_ARCHIVE_DIR is set (unset, empty,
 * or "0" leaves DXMT unchanged), winemetal loads prior .mtlarchive chunks from the folder,
 * checks them first with MTLPipelineOptionFailOnBinaryArchiveMiss, and records only newly
 * compiled pipelines into a writable chunk archive. Serialization is idle-gated (never runs
 * concurrently with pipeline builds) to avoid Metal's concurrent-archive SIGSEGV, writes
 * atomically via .tmp + rename, deletes corrupt/incompatible chunks, and enforces a byte budget. */
static struct {
  bool initialized;
  bool on;
  bool log_enabled;
  id<MTLDevice> device;
  NSMutableArray<id<MTLBinaryArchive>> *lookup_archives;
  id<MTLBinaryArchive> writer;
  NSString *dir;
  NSString *session;
  uint32_t chunk;
  _Atomic uint32_t pending;
  _Atomic uint32_t hits;
  _Atomic uint32_t misses;
  uint64_t idle_ns;
  uint64_t flush_ns;
  uint64_t last_write_ns;
  uint64_t max_bytes;
  dispatch_source_t timer;
} fw_dxmt_archive;

static pthread_mutex_t fw_dxmt_init_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t fw_dxmt_writer_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t fw_dxmt_gate_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t fw_dxmt_gate_cond = PTHREAD_COND_INITIALIZER;
static unsigned fw_dxmt_building;
static bool fw_dxmt_writing;
static uint64_t fw_dxmt_last_build_ns;

static uint64_t
fw_dxmt_now_ns(void) {
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static uint64_t
fw_dxmt_env_u64(const char *name, uint64_t fallback) {
  const char *v = getenv(name);
  if (!v || !v[0])
    return fallback;
  char *end = NULL;
  unsigned long long parsed = strtoull(v, &end, 10);
  if (end == v || (end && *end != '\0'))
    return fallback;
  return (uint64_t)parsed;
}

/* The app passes MiB; only an explicit zero disables the budget. */
static uint64_t
fw_dxmt_archive_max_bytes(void) {
  const uint64_t fallback = UINT64_C(32768) << 20;
  const char *s = getenv("FW_DXMT_PIPELINE_ARCHIVE_MAX_MB");
  if (!s || !*s)
    return fallback;
  uint64_t mib = 0;
  for (; *s; ++s) {
    unsigned digit = *s - '0';
    if (digit > 9 || mib > ((UINT64_MAX >> 20) - digit) / 10)
      return fallback;
    mib = mib * 10 + digit;
  }
  return mib << 20;
}

static void
fw_dxmt_gate_build_begin(void) {
  pthread_mutex_lock(&fw_dxmt_gate_lock);
  while (fw_dxmt_writing)
    pthread_cond_wait(&fw_dxmt_gate_cond, &fw_dxmt_gate_lock);
  fw_dxmt_building++;
  fw_dxmt_last_build_ns = fw_dxmt_now_ns();
  pthread_mutex_unlock(&fw_dxmt_gate_lock);
}

static void
fw_dxmt_gate_build_end(void) {
  pthread_mutex_lock(&fw_dxmt_gate_lock);
  fw_dxmt_last_build_ns = fw_dxmt_now_ns();
  if (fw_dxmt_building > 0)
    fw_dxmt_building--;
  if (fw_dxmt_building == 0)
    pthread_cond_broadcast(&fw_dxmt_gate_cond);
  pthread_mutex_unlock(&fw_dxmt_gate_lock);
}

static bool
fw_dxmt_gate_begin_write(uint64_t idle_ns, uint64_t wait_ns) {
  uint64_t deadline = fw_dxmt_now_ns() + wait_ns;
  pthread_mutex_lock(&fw_dxmt_gate_lock);
  for (;;) {
    uint64_t now = fw_dxmt_now_ns();
    if (!fw_dxmt_writing && fw_dxmt_building == 0 && (idle_ns == 0 || now - fw_dxmt_last_build_ns >= idle_ns))
      break;
    if (now >= deadline) {
      pthread_mutex_unlock(&fw_dxmt_gate_lock);
      return false;
    }
    uint64_t until = deadline - now;
    if (until > 100000000ull)
      until = 100000000ull;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t t = (uint64_t)ts.tv_nsec + until;
    ts.tv_sec += t / 1000000000ull;
    ts.tv_nsec = t % 1000000000ull;
    pthread_cond_timedwait(&fw_dxmt_gate_cond, &fw_dxmt_gate_lock, &ts);
  }
  fw_dxmt_writing = true;
  pthread_mutex_unlock(&fw_dxmt_gate_lock);
  return true;
}

static void
fw_dxmt_gate_end_write(void) {
  pthread_mutex_lock(&fw_dxmt_gate_lock);
  fw_dxmt_writing = false;
  pthread_cond_broadcast(&fw_dxmt_gate_cond);
  pthread_mutex_unlock(&fw_dxmt_gate_lock);
}

static void
fw_dxmt_archive_prune(bool startup) {
  if (!startup && !fw_dxmt_archive.max_bytes)
    return;
  @autoreleasepool {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSArray<NSString *> *names = [fm contentsOfDirectoryAtPath:fw_dxmt_archive.dir error:nil];
    if (!names)
      return;
    NSMutableArray<NSDictionary *> *chunks = [NSMutableArray array];
    uint64_t total_bytes = 0;
    for (NSString *name in names) {
      NSString *full = [fw_dxmt_archive.dir stringByAppendingPathComponent:name];
      if (startup && [name hasSuffix:@".tmp"]) {
        [fm removeItemAtPath:full error:nil];
        continue;
      }
      if (!fw_dxmt_archive.max_bytes ||
          (![name hasSuffix:@".mtlarchive"] && ![name hasSuffix:@".mtl4archive"]))
        continue;
      NSDictionary *attrs = [fm attributesOfItemAtPath:full error:NULL];
      if (![attrs[NSFileType] isEqualToString:NSFileTypeRegular])
        continue;
      NSDate *mtime = attrs[NSFileModificationDate] ?: [NSDate distantPast];
      uint64_t fsize = [attrs[NSFileSize] unsignedLongLongValue];
      total_bytes += fsize;
      [chunks addObject:@{@"path": full, @"mtime": mtime, @"size": @(fsize)}];
    }
    if (total_bytes <= fw_dxmt_archive.max_bytes)
      return;
    [chunks sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
      return [a[@"mtime"] compare:b[@"mtime"]];
    }];
    for (NSDictionary *entry in chunks) {
      if (total_bytes <= fw_dxmt_archive.max_bytes)
        break;
      if ([fm removeItemAtPath:entry[@"path"] error:NULL])
        total_bytes -= [entry[@"size"] unsignedLongLongValue];
    }
  }
}

static void
fw_dxmt_archive_flush(uint64_t idle_ns, uint64_t wait_ns) {
  if (!fw_dxmt_archive.on || atomic_load(&fw_dxmt_archive.pending) == 0)
    return;
  if (!fw_dxmt_gate_begin_write(idle_ns, wait_ns))
    return;

  @autoreleasepool {
    uint32_t count = atomic_load(&fw_dxmt_archive.pending);
    if (count > 0 && fw_dxmt_archive.writer) {
      uint32_t idx = ++fw_dxmt_archive.chunk;
      NSString *finalName = [NSString stringWithFormat:@"%@-%u.mtlarchive", fw_dxmt_archive.session, idx];
      NSString *finalPath = [fw_dxmt_archive.dir stringByAppendingPathComponent:finalName];
      NSString *tmpPath = [finalPath stringByAppendingString:@".tmp"];
      NSURL *tmpURL = [NSURL fileURLWithPath:tmpPath];
      NSError *err = nil;
      if ([fw_dxmt_archive.writer serializeToURL:tmpURL error:&err] && !err) {
        if (rename([tmpPath fileSystemRepresentation], [finalPath fileSystemRepresentation]) == 0) {
          if (fw_dxmt_archive.log_enabled) {
            fprintf(stderr, "dxmt-archive: wrote %s (%u pipelines, hits=%u, misses=%u)\n",
                    [finalName UTF8String], count,
                    atomic_load(&fw_dxmt_archive.hits), atomic_load(&fw_dxmt_archive.misses));
          }
          /* Load the newly written chunk so later in-process rebuilds can hit it too. */
          MTLBinaryArchiveDescriptor *reloadDesc = [[MTLBinaryArchiveDescriptor alloc] init];
          reloadDesc.url = [NSURL fileURLWithPath:finalPath];
          NSError *reloadErr = nil;
          id<MTLBinaryArchive> loaded = [fw_dxmt_archive.device newBinaryArchiveWithDescriptor:reloadDesc error:&reloadErr];
          [reloadDesc release];
          if (loaded) {
            [fw_dxmt_archive.lookup_archives insertObject:loaded atIndex:0];
            [loaded release];
          }
          /* Swap in a fresh empty writable archive for future misses. */
          MTLBinaryArchiveDescriptor *freshDesc = [[MTLBinaryArchiveDescriptor alloc] init];
          id<MTLBinaryArchive> fresh = [fw_dxmt_archive.device newBinaryArchiveWithDescriptor:freshDesc error:nil];
          [freshDesc release];
          if (fresh) {
            [fw_dxmt_archive.writer release];
            fw_dxmt_archive.writer = fresh;
          }
          atomic_store(&fw_dxmt_archive.pending, 0);
          fw_dxmt_archive.last_write_ns = fw_dxmt_now_ns();
          fw_dxmt_archive_prune(false);
        } else {
          unlink([tmpPath fileSystemRepresentation]);
        }
      } else {
        unlink([tmpPath fileSystemRepresentation]);
        if (fw_dxmt_archive.log_enabled) {
          fprintf(stderr, "dxmt-archive: serialize failed: %s\n",
                  err ? [[err localizedDescription] UTF8String] : "unknown");
        }
      }
    }
  }
  fw_dxmt_gate_end_write();
}

static void
fw_dxmt_archive_atexit(void) {
  if (!fw_dxmt_archive.on)
    return;
  if (fw_dxmt_archive.timer) {
    dispatch_source_cancel(fw_dxmt_archive.timer);
    fw_dxmt_archive.timer = NULL;
  }
  fw_dxmt_archive_flush(0, 3000000000ull);
}

static void
fw_dxmt_archive_ensure_init(id<MTLDevice> device) {
  if (__builtin_expect(fw_dxmt_archive.initialized, 1))
    return;
  pthread_mutex_lock(&fw_dxmt_init_lock);
  if (fw_dxmt_archive.initialized) {
    pthread_mutex_unlock(&fw_dxmt_init_lock);
    return;
  }

  const char *env_dir = getenv("FW_DXMT_PIPELINE_ARCHIVE_DIR");
  if (!env_dir || !env_dir[0] || (env_dir[0] == '0' && env_dir[1] == '\0') || !device) {
    fw_dxmt_archive.on = false;
    fw_dxmt_archive.initialized = true;
    pthread_mutex_unlock(&fw_dxmt_init_lock);
    return;
  }

  @autoreleasepool {
    NSString *dir = [NSString stringWithUTF8String:env_dir];
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *dirErr = nil;
    if (![fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&dirErr]) {
      fw_dxmt_archive.on = false;
      fw_dxmt_archive.initialized = true;
      pthread_mutex_unlock(&fw_dxmt_init_lock);
      return;
    }

    fw_dxmt_archive.dir = [dir retain];
    fw_dxmt_archive.device = [device retain];
    fw_dxmt_archive.log_enabled = fw_dxmt_env_u64("FW_DXMT_PIPELINE_ARCHIVE_LOG", 0) != 0;
    fw_dxmt_archive.idle_ns = fw_dxmt_env_u64("FW_DXMT_PIPELINE_ARCHIVE_IDLE_S", 5) * 1000000000ull;
    fw_dxmt_archive.flush_ns = fw_dxmt_env_u64("FW_DXMT_PIPELINE_ARCHIVE_FLUSH_S", 60) * 1000000000ull;
    fw_dxmt_archive.max_bytes = fw_dxmt_archive_max_bytes();
    if (fw_dxmt_archive.log_enabled)
      fprintf(stderr, "dxmt-archive: byte budget %llu (0 unlimited)\n", (unsigned long long)fw_dxmt_archive.max_bytes);
    fw_dxmt_archive.session = [[NSString stringWithFormat:@"%ld-%d", (long)time(NULL), (int)getpid()] retain];
    fw_dxmt_archive.lookup_archives = [[NSMutableArray alloc] init];
    fw_dxmt_archive.last_write_ns = fw_dxmt_now_ns();

    /* Clean stale .tmp files and enforce limits before loading existing chunks. */
    fw_dxmt_archive_prune(true);

    NSArray<NSString *> *names = [fm contentsOfDirectoryAtPath:dir error:nil];
    NSMutableArray<NSDictionary *> *entries = [NSMutableArray array];
    for (NSString *name in names) {
      if (![name hasSuffix:@".mtlarchive"])
        continue;
      NSString *full = [dir stringByAppendingPathComponent:name];
      NSDictionary *attrs = [fm attributesOfItemAtPath:full error:nil];
      NSDate *mtime = attrs[NSFileModificationDate] ?: [NSDate distantPast];
      [entries addObject:@{@"path": full, @"mtime": mtime}];
    }
    /* Load newest chunks first so lookup finds recent pipelines first. */
    [entries sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
      return [b[@"mtime"] compare:a[@"mtime"]];
    }];
    for (NSDictionary *entry in entries) {
      NSString *path = entry[@"path"];
      MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
      desc.url = [NSURL fileURLWithPath:path];
      NSError *loadErr = nil;
      id<MTLBinaryArchive> arch = [device newBinaryArchiveWithDescriptor:desc error:&loadErr];
      [desc release];
      if (arch && !loadErr) {
        [fw_dxmt_archive.lookup_archives addObject:arch];
        [arch release];
      } else {
        /* Corrupt or incompatible chunk (different macOS/GPU): delete it. */
        [fm removeItemAtPath:path error:nil];
        if (fw_dxmt_archive.log_enabled) {
          fprintf(stderr, "dxmt-archive: removed incompatible chunk %s\n", [path UTF8String]);
        }
      }
    }

    MTLBinaryArchiveDescriptor *writerDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    fw_dxmt_archive.writer = [device newBinaryArchiveWithDescriptor:writerDesc error:nil];
    [writerDesc release];

    if (fw_dxmt_archive.writer) {
      fw_dxmt_archive.on = true;
      dispatch_queue_t q = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_BACKGROUND, 0);
      dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
      if (timer) {
        dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC),
                                  5 * NSEC_PER_SEC, 1 * NSEC_PER_SEC);
        dispatch_source_set_event_handler(timer, ^{
          if (atomic_load(&fw_dxmt_archive.pending) == 0)
            return;
          uint64_t now = fw_dxmt_now_ns();
          if (now - fw_dxmt_archive.last_write_ns >= fw_dxmt_archive.flush_ns) {
            fw_dxmt_archive_flush(fw_dxmt_archive.idle_ns, 200000000ull);
          }
        });
        dispatch_resume(timer);
        fw_dxmt_archive.timer = timer;
      }
      atexit(fw_dxmt_archive_atexit);
      if (fw_dxmt_archive.log_enabled) {
        fprintf(stderr, "dxmt-archive: enabled at %s (%lu existing chunks)\n",
                env_dir, (unsigned long)fw_dxmt_archive.lookup_archives.count);
      }
    } else {
      fw_dxmt_archive.on = false;
    }
  }

  fw_dxmt_archive.initialized = true;
  pthread_mutex_unlock(&fw_dxmt_init_lock);
}

/* Phase 4a: Metal 4 compiler + unspecialized base PSO + specialization + MTL4Archive.
 * Controlled via DXMT_M4_COMPILER=1 (enabled) or DXMT_M4_COMPILER=trace (enabled + stats).
 * Zero PE/unixcall ABI changes: function (library, name, constants) metadata is attached
 * to id<MTLFunction> via objc_setAssociatedObject strictly when opted in. */
#if defined(MAC_OS_VERSION_26_0)
@interface WMT4FuncMeta : NSObject
@property (nonatomic, retain) id<MTLLibrary> library;
@property (nonatomic, copy) NSString *name;
@property (nonatomic, copy) MTLFunctionConstantValues *constants;
@end

@implementation WMT4FuncMeta
- (void)dealloc {
  [_library release];
  [_name release];
  [_constants release];
  [super dealloc];
}
@end

@interface WMT4BasePSOEntry : NSObject
@property (nonatomic, retain) id<MTLFunction> vsFunc;
@property (nonatomic, retain) id<MTLFunction> fsFunc;
@property (nonatomic, retain) id<MTLRenderPipelineState> basePSO;
@end

@implementation WMT4BasePSOEntry
- (void)dealloc {
  [_vsFunc release];
  [_fsFunc release];
  [_basePSO release];
  [super dealloc];
}
@end

static char g_wmt4_fn_meta_key;
static int g_wmt4_comp_mode = -1; /* -1=uninit, 0=off, 1=on, 2=trace */

static inline int
wmt4_compiler_mode(void) {
  int m = __atomic_load_n(&g_wmt4_comp_mode, __ATOMIC_RELAXED);
  if (__builtin_expect(m >= 0, 1))
    return m;
  const char *env = getenv("DXMT_M4_COMPILER");
  if (env && strcmp(env, "trace") == 0)
    m = 2;
  else if (env && strcmp(env, "1") == 0)
    m = 1;
  else
    m = 0;
  __atomic_store_n(&g_wmt4_comp_mode, m, __ATOMIC_RELAXED);
  return m;
}

static void
wmt4_fn_meta_attach(id<MTLFunction> fn, id<MTLLibrary> lib, NSString *name, MTLFunctionConstantValues *constants) {
  if (!fn || !lib || !name || wmt4_compiler_mode() == 0)
    return;
  WMT4FuncMeta *meta = [[WMT4FuncMeta alloc] init];
  meta.library = lib;
  meta.name = name;
  meta.constants = constants;
  objc_setAssociatedObject(fn, &g_wmt4_fn_meta_key, meta, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  [meta release];
}

API_AVAILABLE(macos(26.0))
static MTL4FunctionDescriptor *
wmt4_fn_desc_from_func(id<MTLFunction> fn) {
  if (!fn)
    return nil;
  WMT4FuncMeta *meta = objc_getAssociatedObject(fn, &g_wmt4_fn_meta_key);
  if (!meta || !meta.library || !meta.name)
    return nil;
  MTL4LibraryFunctionDescriptor *libDesc = [[MTL4LibraryFunctionDescriptor alloc] init];
  libDesc.library = meta.library;
  libDesc.name = meta.name;
  if (meta.constants) {
    MTL4SpecializedFunctionDescriptor *specDesc = [[MTL4SpecializedFunctionDescriptor alloc] init];
    specDesc.functionDescriptor = libDesc;
    specDesc.constantValues = meta.constants;
    [libDesc release];
    return specDesc;
  }
  return libDesc;
}

static struct {
  bool initialized;
  bool on;
  bool archive_on;
  bool trace;
  id<MTLDevice> device;
  id<MTL4Compiler> base_compiler;
  id<MTL4Compiler> spec_compiler;
  id<MTL4PipelineDataSetSerializer> serializer;
  NSMutableArray<id<MTL4Archive>> *lookup_archives;
  NSMutableDictionary<NSString *, WMT4BasePSOEntry *> *base_cache;
  NSString *dir;
  NSString *session;
  uint32_t chunk;
  _Atomic uint32_t pending;
  _Atomic uint32_t exact_hits;
  _Atomic uint32_t base_cache_hits;
  _Atomic uint32_t archive_base_hits;
  _Atomic uint32_t base_misses;
  _Atomic uint32_t spec_count;
  _Atomic uint32_t comp_hits;
  _Atomic uint32_t comp_misses;
  _Atomic uint32_t fallbacks;
  _Atomic uint64_t base_compile_ns;
  _Atomic uint64_t spec_compile_ns;
  uint64_t idle_ns;
  uint64_t flush_ns;
  uint64_t last_write_ns;
  uint64_t max_bytes;
  dispatch_source_t timer;
} fw_dxmt_m4c;

static pthread_mutex_t fw_dxmt_m4c_init_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t fw_dxmt_m4c_base_lock = PTHREAD_MUTEX_INITIALIZER;
static const NSUInteger WMT4_BASE_CACHE_MAX = 4096;

API_AVAILABLE(macos(26.0))
static void
fw_dxmt_m4c_prune(bool startup) {
  if (!fw_dxmt_m4c.dir || (!startup && !fw_dxmt_m4c.max_bytes))
    return;
  @autoreleasepool {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSArray<NSString *> *names = [fm contentsOfDirectoryAtPath:fw_dxmt_m4c.dir error:nil];
    if (!names)
      return;
    NSMutableArray<NSDictionary *> *chunks = [NSMutableArray array];
    uint64_t total_bytes = 0;
    for (NSString *name in names) {
      NSString *full = [fw_dxmt_m4c.dir stringByAppendingPathComponent:name];
      if (startup && [name hasSuffix:@".tmp"]) {
        [fm removeItemAtPath:full error:nil];
        continue;
      }
      if (!fw_dxmt_m4c.max_bytes ||
          (![name hasSuffix:@".mtl4archive"] && ![name hasSuffix:@".mtlarchive"]))
        continue;
      NSDictionary *attrs = [fm attributesOfItemAtPath:full error:NULL];
      if (![attrs[NSFileType] isEqualToString:NSFileTypeRegular])
        continue;
      NSDate *mtime = attrs[NSFileModificationDate] ?: [NSDate distantPast];
      uint64_t fsize = [attrs[NSFileSize] unsignedLongLongValue];
      total_bytes += fsize;
      [chunks addObject:@{@"path": full, @"mtime": mtime, @"size": @(fsize)}];
    }
    if (total_bytes <= fw_dxmt_m4c.max_bytes)
      return;
    [chunks sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
      return [a[@"mtime"] compare:b[@"mtime"]];
    }];
    for (NSDictionary *entry in chunks) {
      if (total_bytes <= fw_dxmt_m4c.max_bytes)
        break;
      if ([fm removeItemAtPath:entry[@"path"] error:NULL])
        total_bytes -= [entry[@"size"] unsignedLongLongValue];
    }
  }
}

API_AVAILABLE(macos(26.0))
static void
fw_dxmt_m4c_flush(uint64_t idle_ns, uint64_t wait_ns) {
  if (!fw_dxmt_m4c.archive_on || atomic_load(&fw_dxmt_m4c.pending) == 0)
    return;
  if (!fw_dxmt_gate_begin_write(idle_ns, wait_ns))
    return;
  @autoreleasepool {
    uint32_t count = atomic_load(&fw_dxmt_m4c.pending);
    if (count > 0 && fw_dxmt_m4c.serializer) {
      uint32_t idx = ++fw_dxmt_m4c.chunk;
      NSString *finalName = [NSString stringWithFormat:@"%@-%u.mtl4archive", fw_dxmt_m4c.session, idx];
      NSString *finalPath = [fw_dxmt_m4c.dir stringByAppendingPathComponent:finalName];
      NSString *tmpPath = [finalPath stringByAppendingString:@".tmp"];
      NSURL *tmpURL = [NSURL fileURLWithPath:tmpPath];
      NSError *err = nil;
      if ([fw_dxmt_m4c.serializer serializeAsArchiveAndFlushToURL:tmpURL error:&err] && !err) {
        if (rename([tmpPath fileSystemRepresentation], [finalPath fileSystemRepresentation]) == 0) {
          if (fw_dxmt_m4c.trace) {
            uint32_t bm = atomic_load(&fw_dxmt_m4c.base_misses);
            uint32_t sc = atomic_load(&fw_dxmt_m4c.spec_count);
            uint64_t bns = atomic_load(&fw_dxmt_m4c.base_compile_ns);
            uint64_t sns = atomic_load(&fw_dxmt_m4c.spec_compile_ns);
            fprintf(stderr,
                    "dxmt-m4c: wrote %s (%u pipelines | exactHits=%u baseCacheHits=%u archBaseHits=%u baseMiss=%u spec=%u compHits=%u compMiss=%u fallbacks=%u avgBaseMs=%.3f avgSpecMs=%.3f)\n",
                    [finalName UTF8String], count,
                    atomic_load(&fw_dxmt_m4c.exact_hits),
                    atomic_load(&fw_dxmt_m4c.base_cache_hits),
                    atomic_load(&fw_dxmt_m4c.archive_base_hits),
                    bm, sc,
                    atomic_load(&fw_dxmt_m4c.comp_hits),
                    atomic_load(&fw_dxmt_m4c.comp_misses),
                    atomic_load(&fw_dxmt_m4c.fallbacks),
                    bm ? (double)bns / (double)bm / 1e6 : 0.0,
                    sc ? (double)sns / (double)sc / 1e6 : 0.0);
            fflush(stderr);
          }
          NSError *reloadErr = nil;
          id<MTL4Archive> loaded = [fw_dxmt_m4c.device newArchiveWithURL:[NSURL fileURLWithPath:finalPath] error:&reloadErr];
          if (loaded) {
            [fw_dxmt_m4c.lookup_archives insertObject:loaded atIndex:0];
            [loaded release];
          }
          /* Rotate serializer + base_compiler so memory stays bounded. */
          MTL4PipelineDataSetSerializerDescriptor *sd = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
          sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
          id<MTL4PipelineDataSetSerializer> freshSer = [fw_dxmt_m4c.device newPipelineDataSetSerializerWithDescriptor:sd];
          [sd release];
          if (freshSer) {
            MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
            cd.label = @"MaltDXMT4BaseCompiler";
            cd.pipelineDataSetSerializer = freshSer;
            id<MTL4Compiler> freshComp = [fw_dxmt_m4c.device newCompilerWithDescriptor:cd error:nil];
            [cd release];
            if (freshComp) {
              [fw_dxmt_m4c.base_compiler release];
              [fw_dxmt_m4c.serializer release];
              fw_dxmt_m4c.base_compiler = freshComp;
              fw_dxmt_m4c.serializer = freshSer;
            } else {
              [freshSer release];
            }
          }
          atomic_store(&fw_dxmt_m4c.pending, 0);
          fw_dxmt_m4c.last_write_ns = fw_dxmt_now_ns();
          fw_dxmt_m4c_prune(false);
        } else {
          unlink([tmpPath fileSystemRepresentation]);
        }
      } else {
        unlink([tmpPath fileSystemRepresentation]);
        if (fw_dxmt_m4c.trace) {
          fprintf(stderr, "dxmt-m4c: serialize failed: %s\n",
                  err ? [[err localizedDescription] UTF8String] : "unknown");
          fflush(stderr);
        }
      }
    }
  }
  fw_dxmt_gate_end_write();
}

API_AVAILABLE(macos(26.0))
static void
fw_dxmt_m4c_atexit(void) {
  if (!fw_dxmt_m4c.on)
    return;
  if (fw_dxmt_m4c.timer) {
    dispatch_source_cancel(fw_dxmt_m4c.timer);
    fw_dxmt_m4c.timer = NULL;
  }
  if (fw_dxmt_m4c.archive_on)
    fw_dxmt_m4c_flush(0, 3000000000ull);
  if (fw_dxmt_m4c.trace) {
    uint32_t bm = atomic_load(&fw_dxmt_m4c.base_misses);
    uint32_t sc = atomic_load(&fw_dxmt_m4c.spec_count);
    uint64_t bns = atomic_load(&fw_dxmt_m4c.base_compile_ns);
    uint64_t sns = atomic_load(&fw_dxmt_m4c.spec_compile_ns);
    fprintf(stderr,
            "[dxmt-m4c] exactHits=%u baseCacheHits=%u archBaseHits=%u baseMiss=%u spec=%u compHits=%u compMiss=%u fallbacks=%u avgBaseMs=%.3f avgSpecMs=%.3f\n",
            atomic_load(&fw_dxmt_m4c.exact_hits),
            atomic_load(&fw_dxmt_m4c.base_cache_hits),
            atomic_load(&fw_dxmt_m4c.archive_base_hits),
            bm, sc,
            atomic_load(&fw_dxmt_m4c.comp_hits),
            atomic_load(&fw_dxmt_m4c.comp_misses),
            atomic_load(&fw_dxmt_m4c.fallbacks),
            bm ? (double)bns / (double)bm / 1e6 : 0.0,
            sc ? (double)sns / (double)sc / 1e6 : 0.0);
    fflush(stderr);
  }
}

API_AVAILABLE(macos(26.0))
static bool
fw_dxmt_m4c_ensure_init(id<MTLDevice> device) {
  int mode = wmt4_compiler_mode();
  if (mode == 0 || !device)
    return false;
  if (__builtin_expect(fw_dxmt_m4c.initialized, 1))
    return fw_dxmt_m4c.on;
  pthread_mutex_lock(&fw_dxmt_m4c_init_lock);
  if (fw_dxmt_m4c.initialized) {
    bool on = fw_dxmt_m4c.on;
    pthread_mutex_unlock(&fw_dxmt_m4c_init_lock);
    return on;
  }
  if (![device respondsToSelector:@selector(newCompilerWithDescriptor:error:)] ||
      ![device respondsToSelector:@selector(newPipelineDataSetSerializerWithDescriptor:)]) {
    fw_dxmt_m4c.on = false;
    fw_dxmt_m4c.initialized = true;
    pthread_mutex_unlock(&fw_dxmt_m4c_init_lock);
    return false;
  }

  @autoreleasepool {
    fw_dxmt_m4c.device = [device retain];
    fw_dxmt_m4c.trace = (mode == 2) || (fw_dxmt_env_u64("FW_DXMT_PIPELINE_ARCHIVE_LOG", 0) != 0);
    fw_dxmt_m4c.base_cache = [[NSMutableDictionary alloc] init];
    fw_dxmt_m4c.lookup_archives = [[NSMutableArray alloc] init];

    const char *env_dir = getenv("FW_DXMT_PIPELINE_ARCHIVE_DIR");
    if (env_dir && env_dir[0] && !(env_dir[0] == '0' && env_dir[1] == '\0')) {
      NSString *dir = [NSString stringWithUTF8String:env_dir];
      NSFileManager *fm = [NSFileManager defaultManager];
      NSError *dirErr = nil;
      if ([fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:&dirErr]) {
        fw_dxmt_m4c.dir = [dir retain];
        fw_dxmt_m4c.idle_ns = fw_dxmt_env_u64("FW_DXMT_PIPELINE_ARCHIVE_IDLE_S", 5) * 1000000000ull;
        fw_dxmt_m4c.flush_ns = fw_dxmt_env_u64("FW_DXMT_PIPELINE_ARCHIVE_FLUSH_S", 60) * 1000000000ull;
        fw_dxmt_m4c.max_bytes = fw_dxmt_archive_max_bytes();
        fw_dxmt_m4c.session = [[NSString stringWithFormat:@"%ld-%d", (long)time(NULL), (int)getpid()] retain];
        fw_dxmt_m4c.last_write_ns = fw_dxmt_now_ns();
        fw_dxmt_m4c_prune(true);

        NSArray<NSString *> *names = [fm contentsOfDirectoryAtPath:dir error:nil];
        NSMutableArray<NSDictionary *> *entries = [NSMutableArray array];
        for (NSString *name in names) {
          if (![name hasSuffix:@".mtl4archive"] && ![name hasSuffix:@".mtlarchive"])
            continue;
          NSString *full = [dir stringByAppendingPathComponent:name];
          NSDictionary *attrs = [fm attributesOfItemAtPath:full error:nil];
          NSDate *mtime = attrs[NSFileModificationDate] ?: [NSDate distantPast];
          [entries addObject:@{@"path": full, @"mtime": mtime}];
        }
        [entries sortUsingComparator:^NSComparisonResult(NSDictionary *a, NSDictionary *b) {
          return [b[@"mtime"] compare:a[@"mtime"]];
        }];
        for (NSDictionary *entry in entries) {
          NSString *path = entry[@"path"];
          NSError *loadErr = nil;
          id<MTL4Archive> arch = [device newArchiveWithURL:[NSURL fileURLWithPath:path] error:&loadErr];
          if (arch && !loadErr) {
            [fw_dxmt_m4c.lookup_archives addObject:arch];
            [arch release];
          } else {
            if ([path hasSuffix:@".mtl4archive"])
              [fm removeItemAtPath:path error:nil];
            if (fw_dxmt_m4c.trace) {
              fprintf(stderr, "dxmt-m4c: skipped incompatible archive %s\n", [path UTF8String]);
            }
          }
        }
        MTL4PipelineDataSetSerializerDescriptor *sd = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        fw_dxmt_m4c.serializer = [device newPipelineDataSetSerializerWithDescriptor:sd];
        [sd release];
        if (fw_dxmt_m4c.serializer)
          fw_dxmt_m4c.archive_on = true;
      }
    }

    MTL4CompilerDescriptor *bcd = [[MTL4CompilerDescriptor alloc] init];
    bcd.label = @"MaltDXMT4BaseCompiler";
    bcd.pipelineDataSetSerializer = fw_dxmt_m4c.serializer;
    NSError *err1 = nil;
    fw_dxmt_m4c.base_compiler = [device newCompilerWithDescriptor:bcd error:&err1];
    [bcd release];

    MTL4CompilerDescriptor *scd = [[MTL4CompilerDescriptor alloc] init];
    scd.label = @"MaltDXMT4SpecCompiler";
    NSError *err2 = nil;
    fw_dxmt_m4c.spec_compiler = [device newCompilerWithDescriptor:scd error:&err2];
    [scd release];

    if (fw_dxmt_m4c.base_compiler && fw_dxmt_m4c.spec_compiler) {
      fw_dxmt_m4c.on = true;
      if (fw_dxmt_m4c.archive_on) {
        dispatch_queue_t q = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_BACKGROUND, 0);
        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
        if (timer) {
          uint64_t period_ns = fw_dxmt_m4c.flush_ns < 5000000000ull ? fw_dxmt_m4c.flush_ns : 5000000000ull;
          if (period_ns < 1000000000ull)
            period_ns = 1000000000ull;
          dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)period_ns),
                                    period_ns, 500000000ull);
          dispatch_source_set_event_handler(timer, ^{
            if (atomic_load(&fw_dxmt_m4c.pending) == 0)
              return;
            uint64_t now = fw_dxmt_now_ns();
            if (now - fw_dxmt_m4c.last_write_ns >= fw_dxmt_m4c.flush_ns) {
              fw_dxmt_m4c_flush(fw_dxmt_m4c.idle_ns, 200000000ull);
            }
          });
          dispatch_resume(timer);
          fw_dxmt_m4c.timer = timer;
        }
      }
      atexit(fw_dxmt_m4c_atexit);
      if (fw_dxmt_m4c.trace) {
        fprintf(stderr, "dxmt-m4c: enabled (archive=%d, lookupChunks=%lu, dir=%s)\n",
                fw_dxmt_m4c.archive_on ? 1 : 0,
                (unsigned long)fw_dxmt_m4c.lookup_archives.count,
                fw_dxmt_m4c.dir ? [fw_dxmt_m4c.dir UTF8String] : "none");
        fflush(stderr);
      }
    } else {
      fw_dxmt_m4c.on = false;
      fw_dxmt_m4c.archive_on = false;
    }
  }

  fw_dxmt_m4c.initialized = true;
  pthread_mutex_unlock(&fw_dxmt_m4c_init_lock);
  return fw_dxmt_m4c.on;
}
#endif

/* FineWine: whether a picture smaller than its window is to be upscaled by MetalFX. The
 * switch can be thrown while the program runs: FINEWINE_METALFX_AUTO=0 starts with it off,
 * and the state of the notification "finewine.metalfx.<process id>" overrides that (1 on,
 * 2 off, 0 not said), which is what the Mac driver's View menu and the FineWine app set.
 * MoltenVK reads the same switch for Vulkan swap chains. Looked up four times a second. */
static int
finewine_upscaling_wanted(void) {
  static _Atomic int token = NOTIFY_TOKEN_INVALID, by_default = -1, last = 1;
  static _Atomic uint64_t checked;
  uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW), state = 0;
  int t;

  if (by_default < 0) {
    const char *e = getenv("FINEWINE_METALFX_AUTO");
    char name[64];
    snprintf(name, sizeof(name), "finewine.metalfx.%d", getpid());
    if (notify_register_check(name, &t) == NOTIFY_STATUS_OK)
      token = t;
    by_default = !(e && e[0] == '0');
    last = by_default;
  } else if (now - checked < 250000000ull) {
    return last;
  }
  checked = now;
  if (token != NOTIFY_TOKEN_INVALID && notify_get_state(token, &state) == NOTIFY_STATUS_OK && state)
    last = state == 1;
  else
    last = by_default;
  return last;
}
#include "../airconv_thunks.h"

#include "finewine_window.h"
#include "finewine_shader_activity.h"

/* FineWine: the overlay while shaders compile (Wine runtime patch 0098). Every DXBC-to-AIR
 * translation counts, on whatever thread it runs. A pipeline state counts only when it is made
 * on one of the Direct3D 11 pipeline workers, which mark themselves with
 * WMTSetShaderCompileThread: DXMT's own pipelines (clears, blits, presenter) are made on the
 * application, encode and present threads and stay out of the count. */
static __thread int fw_game_compile_thread;

#define FW_COMPILE(expr)                                                                       \
  do {                                                                                         \
    struct finewine_shader_activity *fw_t = finewine_shader_compile_begin();                   \
    expr;                                                                                      \
    finewine_shader_compile_end(fw_t);                                                         \
  } while (0)

#define FW_GAME_COMPILE(expr)                                                                  \
  do {                                                                                         \
    struct finewine_shader_activity *fw_t =                                                    \
        fw_game_compile_thread ? finewine_shader_compile_begin() : NULL;                       \
    expr;                                                                                      \
    finewine_shader_compile_end(fw_t);                                                         \
  } while (0)

typedef int NTSTATUS;
#define STATUS_SUCCESS 0
#define STATUS_UNSUCCESSFUL 0xC0000001

void
execute_on_main(dispatch_block_t block) {
  if ([NSThread isMainThread]) {
    block();
  } else {
    dispatch_sync(dispatch_get_main_queue(), block);
  }
}

static NTSTATUS
_NSObject_retain(NSObject **obj) {
  [*obj retain];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSObject_release(NSObject **obj) {
  [*obj release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSArray_object(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(NSArray *)params->handle objectAtIndex:params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSArray_count(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(NSArray *)params->handle count];
  return STATUS_SUCCESS;
}

// FineWine: a program that asks for the GPUs is about to render with Direct3D 10 or 11, which
// makes it a game as far as macOS Game Mode is concerned. FineWine names a file in
// FINEWINE_GAME_MARKER; creating it is how the runtime tells FineWine (the same is done for
// Vulkan and Direct3D 12 in Wine's win32u).
static void
finewine_mark_as_game(void) {
  static _Atomic int marked;
  const char *marker = getenv("FINEWINE_GAME_MARKER");
  if (!marker || !*marker || atomic_exchange(&marked, 1))
    return;
  int fd = open(marker, O_WRONLY | O_CREAT, 0644);
  if (fd >= 0)
    close(fd);
}

static NTSTATUS
_MTLCopyAllDevices(void *obj) {
  finewine_mark_as_game();
  struct unixcall_generic_obj_ret *params = obj;
  NSArray<id<MTLDevice>> *devices = MTLCopyAllDevices();
  const char *max_comp = getenv("FW_DXMT_MAX_CONCURRENT_COMPILATION");
  if (max_comp && max_comp[0] == '1' && max_comp[1] == '\0') {
    if (@available(macOS 13.3, *)) {
      bool log_comp = fw_dxmt_env_u64("FW_DXMT_PIPELINE_ARCHIVE_LOG", 0) != 0;
      for (id<MTLDevice> dev in devices) {
        dev.shouldMaximizeConcurrentCompilation = YES;
        if (log_comp) {
          fprintf(stderr, "dxmt-compile: maximized concurrent compilation on %s (max tasks=%lu)\n",
                  [[dev name] UTF8String], (unsigned long)dev.maximumConcurrentCompilationTaskCount);
        }
      }
    }
  }
  params->ret = (obj_handle_t)devices;
  return STATUS_SUCCESS;
}

/* FineWine: track macOS unified-memory pressure (NORMAL=0, WARN=1, CRITICAL=2) via
 * DISPATCH_SOURCE_TYPE_MEMORYPRESSURE so DXGI QueryVideoMemoryInfo can lower Budget before
 * macOS thrashes the VM compressor on 16 GB Macs. DXMT_UMA_BUDGET_MODE=stock disables scaling;
 * DXMT_TEST_MEMORY_PRESSURE=1|2 overrides for automated tests. */
static _Atomic uint32_t finewine_mem_pressure_level = 0;

static uint32_t
finewine_get_memory_pressure_level(void) {
  static dispatch_once_t once;
  static int stock_mode = 0;
  static int test_override = -1;
  dispatch_once(&once, ^{
    const char *mode = getenv("DXMT_UMA_BUDGET_MODE");
    if (mode && strcmp(mode, "stock") == 0)
      stock_mode = 1;
    const char *test = getenv("DXMT_TEST_MEMORY_PRESSURE");
    if (test && (test[0] == '0' || test[0] == '1' || test[0] == '2') && !test[1])
      test_override = test[0] - '0';
    if (!stock_mode && test_override < 0) {
      dispatch_source_t src = dispatch_source_create(
          DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
          DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
              DISPATCH_MEMORYPRESSURE_CRITICAL,
          dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
      if (src) {
        dispatch_source_set_event_handler(src, ^{
          unsigned long flags = dispatch_source_get_data(src);
          uint32_t level = 0;
          if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL)
            level = 2;
          else if (flags & DISPATCH_MEMORYPRESSURE_WARN)
            level = 1;
          atomic_store_explicit(&finewine_mem_pressure_level, level, memory_order_relaxed);
        });
        dispatch_resume(src);
      }
    }
  });
  if (stock_mode)
    return 0;
  if (test_override >= 0)
    return (uint32_t)test_override;
  return atomic_load_explicit(&finewine_mem_pressure_level, memory_order_relaxed);
}

static NTSTATUS
_MTLDevice_recommendedMaxWorkingSetSize(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  id<MTLDevice> dev = (id<MTLDevice>)params->handle;
  uint64_t ws = [dev recommendedMaxWorkingSetSize];
  if ([dev hasUnifiedMemory]) {
    uint32_t level = finewine_get_memory_pressure_level();
    if (level == 1)
      ws = (ws * 3) / 4;       /* WARN: 75% of working set */
    else if (level >= 2)
      ws = (ws * 11) / 20;     /* CRITICAL: 55% of working set */
  }
  params->ret = ws;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_currentAllocatedSize(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle currentAllocatedSize];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_name(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle name];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_getCString(void *obj) {
  struct unixcall_nsstring_getcstring *params = obj;
  params->ret = (uint32_t)[(NSString *)params->str getCString:(char *)wmt_host_ptr((void *)params->buffer_ptr)
                                                    maxLength:params->max_length
                                                     encoding:params->encoding];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newCommandQueue(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newCommandQueueWithMaxCommandBufferCount:params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSAutoreleasePool_alloc_init(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = (obj_handle_t)[[NSAutoreleasePool alloc] init];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandQueue_commandBuffer(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandQueue>)params->handle commandBuffer];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_commit(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  [(id<MTLCommandBuffer>)params->handle commit];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_waitUntilCompleted(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  [(id<MTLCommandBuffer>)params->handle waitUntilCompleted];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_status(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLCommandBuffer>)params->handle status];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSharedEvent(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newSharedEvent];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLSharedEvent_signaledValue(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLSharedEvent>)params->handle signaledValue];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeSignalEvent(void *obj) {
  struct unixcall_generic_obj_obj_uint64_noret *params = obj;
  [(id<MTLCommandBuffer>)params->handle encodeSignalEvent:(id<MTLSharedEvent>)params->arg0 value:params->arg1];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newBuffer(void *obj) {
  struct unixcall_mtldevice_newbuffer *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  struct WMTBufferInfo *info = WMT_HOSTPTR(params->info.ptr);
  id<MTLBuffer> buffer;
  if (WMT_HOSTPTR(info->memory.ptr)) {
    buffer = [device newBufferWithBytesNoCopy:WMT_HOSTPTR(info->memory.ptr)
                                       length:info->length
                                      options:(enum MTLResourceOptions)info->options
                                  deallocator:NULL];
  } else {
    buffer = [device newBufferWithLength:info->length options:(enum MTLResourceOptions)info->options];
    info->memory.ptr = [buffer storageMode] == MTLStorageModePrivate ? NULL : wmt_guest_ptr([buffer contents]);
  }
  params->ret = (obj_handle_t)buffer;
  info->gpu_address = [buffer gpuAddress];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSamplerState(void *obj) {
  struct unixcall_mtldevice_newsamplerstate *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  struct WMTSamplerInfo *info = WMT_HOSTPTR(params->info.ptr);

  MTLSamplerDescriptor *sampler_desc = [[MTLSamplerDescriptor alloc] init];
  sampler_desc.borderColor = (MTLSamplerBorderColor)info->border_color;
  sampler_desc.rAddressMode = (MTLSamplerAddressMode)info->r_address_mode;
  sampler_desc.sAddressMode = (MTLSamplerAddressMode)info->s_address_mode;
  sampler_desc.tAddressMode = (MTLSamplerAddressMode)info->t_address_mode;
  sampler_desc.magFilter = (MTLSamplerMinMagFilter)info->mag_filter;
  sampler_desc.minFilter = (MTLSamplerMinMagFilter)info->min_filter;
  sampler_desc.mipFilter = (MTLSamplerMipFilter)info->mip_filter;
  sampler_desc.compareFunction = (MTLCompareFunction)info->compare_function;
  sampler_desc.lodMaxClamp = info->lod_max_clamp;
  sampler_desc.lodMinClamp = info->lod_min_clamp;
  sampler_desc.maxAnisotropy = info->max_anisotroy;
  sampler_desc.lodAverage = info->lod_average;
  sampler_desc.normalizedCoordinates = info->normalized_coords;
  sampler_desc.supportArgumentBuffers = info->support_argument_buffers;

  id<MTLSamplerState> sampler = [device newSamplerStateWithDescriptor:sampler_desc];
  info->gpu_resource_id = info->support_argument_buffers ? [sampler gpuResourceID]._impl : 0;
  params->ret = (obj_handle_t)sampler;
  [sampler_desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newDepthStencilState(void *obj) {
  struct unixcall_mtldevice_newdepthstencilstate *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  const struct WMTDepthStencilInfo *info = WMT_HOSTPTR(params->info.ptr);

  MTLDepthStencilDescriptor *desc = [[MTLDepthStencilDescriptor alloc] init];
  desc.depthCompareFunction = (MTLCompareFunction)info->depth_compare_function;
  desc.depthWriteEnabled = info->depth_write_enabled;

  if (info->front_stencil.enabled) {
    desc.frontFaceStencil.depthStencilPassOperation = (MTLStencilOperation)info->front_stencil.depth_stencil_pass_op;
    desc.frontFaceStencil.depthFailureOperation = (MTLStencilOperation)info->front_stencil.depth_fail_op;
    desc.frontFaceStencil.stencilFailureOperation = (MTLStencilOperation)info->front_stencil.stencil_fail_op;
    desc.frontFaceStencil.stencilCompareFunction = (MTLCompareFunction)info->front_stencil.stencil_compare_function;
    desc.frontFaceStencil.writeMask = info->front_stencil.write_mask;
    desc.frontFaceStencil.readMask = info->front_stencil.read_mask;
  }

  if (info->back_stencil.enabled) {
    desc.backFaceStencil.depthStencilPassOperation = (MTLStencilOperation)info->back_stencil.depth_stencil_pass_op;
    desc.backFaceStencil.depthFailureOperation = (MTLStencilOperation)info->back_stencil.depth_fail_op;
    desc.backFaceStencil.stencilFailureOperation = (MTLStencilOperation)info->back_stencil.stencil_fail_op;
    desc.backFaceStencil.stencilCompareFunction = (MTLCompareFunction)info->back_stencil.stencil_compare_function;
    desc.backFaceStencil.writeMask = info->back_stencil.write_mask;
    desc.backFaceStencil.readMask = info->back_stencil.read_mask;
  }

  params->ret = (obj_handle_t)[device newDepthStencilStateWithDescriptor:desc];
  [desc release];
  return STATUS_SUCCESS;
}

MTLPixelFormat to_metal_pixel_format(enum WMTPixelFormat format) {
  return (MTLPixelFormat)ORIGINAL_FORMAT(format);
}

void
fill_texture_descriptor(MTLTextureDescriptor *desc, struct WMTTextureInfo *info) {
  desc.textureType = (MTLTextureType)info->type;
  desc.pixelFormat = to_metal_pixel_format(info->pixel_format);
  desc.width = info->width;
  desc.height = info->height;
  desc.depth = info->depth;
  desc.arrayLength = info->array_length;
  desc.mipmapLevelCount = info->mipmap_level_count;
  desc.sampleCount = info->sample_count;
  desc.usage = (MTLTextureUsage)info->usage;
  desc.resourceOptions = (MTLResourceOptions)info->options;
};

void
extract_texture_descriptor(id<MTLTexture> desc, struct WMTTextureInfo *info) {
  info->type = desc.textureType;
  info->pixel_format = desc.pixelFormat;
  info->width = desc.width;
  info->height = desc.height;
  info->depth = desc.depth;
  info->array_length = desc.arrayLength;
  info->mipmap_level_count = desc.mipmapLevelCount;
  info->sample_count = desc.sampleCount;
  info->usage = desc.usage;
  info->options = (enum WMTResourceOptions)desc.resourceOptions;
  info->reserved = 0;
};

static NTSTATUS
_MTLDevice_newTexture(void *obj) {
  struct unixcall_mtldevice_newtexture *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  struct WMTTextureInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
  fill_texture_descriptor(desc, info);

  id<MTLTexture> ret = [device newTextureWithDescriptor:desc];
  params->ret = (obj_handle_t)ret;
  info->gpu_resource_id = [ret gpuResourceID]._impl;
  info->mach_port = 0;

  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBuffer_newTexture(void *obj) {
  struct unixcall_mtlbuffer_newtexture *params = obj;
  id<MTLBuffer> buffer = (id<MTLBuffer>)params->buffer;
  struct WMTTextureInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
  fill_texture_descriptor(desc, info);

  id<MTLTexture> ret = [buffer newTextureWithDescriptor:desc offset:params->offset bytesPerRow:params->bytes_per_row];
  params->ret = (obj_handle_t)ret;
  info->gpu_resource_id = [ret gpuResourceID]._impl;
  info->mach_port = 0;

  [desc release];
  return STATUS_SUCCESS;
}

static inline MTLTextureSwizzleChannels
to_metal_swizzle(struct WMTTextureSwizzleChannels swizzle, enum WMTPixelFormat format) {
  return MTLTextureSwizzleChannelsMake(
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 0, swizzle.r),
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 1, swizzle.g),
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 2, swizzle.b),
      (MTLTextureSwizzle)DECODE_FORMAT_COMPONENT_SWIZZLE(format, 3, swizzle.a)
  );
}

static NTSTATUS
_MTLTexture_newTextureView(void *obj) {
  struct unixcall_mtltexture_newtextureview *params = obj;
  id<MTLTexture> texture = (id<MTLTexture>)params->texture;

  id<MTLTexture> ret = [texture
      newTextureViewWithPixelFormat:to_metal_pixel_format(params->format)
                        textureType:(MTLTextureType)params->texture_type
                             levels:NSMakeRange(params->level_start, params->level_count)
                             slices:NSMakeRange(params->slice_start, params->slice_count)
                            swizzle:to_metal_swizzle(params->swizzle, params->format)];
  params->ret = (obj_handle_t)ret;
  params->gpu_resource_id = [ret gpuResourceID]._impl;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_minimumLinearTextureAlignmentForPixelFormat(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle minimumLinearTextureAlignmentForPixelFormat:to_metal_pixel_format(params->arg)];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newLibrary(void *obj) {
  struct unixcall_mtldevice_newlibrary *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  NSError *err = NULL;
  params->ret_library = (obj_handle_t)[device newLibraryWithData:(dispatch_data_t)params->data error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLLibrary_newFunction(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  id<MTLLibrary> library = (id<MTLLibrary>)params->handle;
  NSString *name = [[NSString alloc] initWithCString:(char *)wmt_host_ptr((void *)params->arg) encoding:NSUTF8StringEncoding];
  id<MTLFunction> fn = [library newFunctionWithName:name];
#if defined(MAC_OS_VERSION_26_0)
  wmt4_fn_meta_attach(fn, library, name, nil);
#endif
  params->ret = (obj_handle_t)fn;
  [name release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_lengthOfBytesUsingEncoding(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = (uint64_t)[(NSString *)params->handle lengthOfBytesUsingEncoding:(NSStringEncoding)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSObject_description(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(NSObject *)params->handle description];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newComputePipelineState(void *obj) {
  struct unixcall_mtldevice_newcomputepso *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  const struct WMTComputePipelineInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLComputePipelineDescriptor *descriptor = [[MTLComputePipelineDescriptor alloc] init];
  NSError *err = NULL;
  descriptor.computeFunction = (id<MTLFunction>)info->compute_function;
  descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = info->tgsize_is_multiple_of_sgwidth;
  descriptor.supportIndirectCommandBuffers = info->support_indirect_command_buffers;
  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_buffers & (1 << i))
      descriptor.buffers[i].mutability = MTLMutabilityImmutable;
  }
  bool use_fw_archive = false;
  if (info->num_binary_archives_for_lookup && WMT_HOSTPTR(info->binary_archives_for_lookup.ptr)) {
    descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)WMT_HOSTPTR(info->binary_archives_for_lookup.ptr)
                                                    count:info->num_binary_archives_for_lookup];
  } else if (!info->fail_on_binary_archive_miss && !info->binary_archive_for_serialization) {
#if defined(MAC_OS_VERSION_26_0)
    if (@available(macOS 26.0, *)) {
      if (fw_dxmt_m4c_ensure_init(device)) {
        MTL4FunctionDescriptor *csDesc = wmt4_fn_desc_from_func((id<MTLFunction>)info->compute_function);
        if (csDesc) {
          MTL4ComputePipelineDescriptor *m4d = [[MTL4ComputePipelineDescriptor alloc] init];
          m4d.computeFunctionDescriptor = csDesc;
          m4d.threadGroupSizeIsMultipleOfThreadExecutionWidth = info->tgsize_is_multiple_of_sgwidth;
          m4d.supportIndirectCommandBuffers = info->support_indirect_command_buffers
                                                  ? MTL4IndirectCommandBufferSupportStateEnabled
                                                  : MTL4IndirectCommandBufferSupportStateDisabled;
          [csDesc release];
          struct finewine_shader_activity *fw_p =
              fw_game_compile_thread ? finewine_shader_pipeline_begin() : NULL;
          fw_dxmt_gate_build_begin();
          id<MTLComputePipelineState> pso = nil;
          bool hit = false;
          for (id<MTL4Archive> arch in fw_dxmt_m4c.lookup_archives) {
            NSError *missErr = nil;
            pso = [arch newComputePipelineStateWithDescriptor:m4d error:&missErr];
            if (pso) {
              hit = true;
              atomic_fetch_add(&fw_dxmt_m4c.comp_hits, 1);
              break;
            }
          }
          if (!pso) {
            NSError *m4err = nil;
            FW_GAME_COMPILE(pso = [fw_dxmt_m4c.base_compiler newComputePipelineStateWithDescriptor:m4d
                                                                              compilerTaskOptions:nil
                                                                                            error:&m4err]);
            if (pso && !m4err) {
              if (fw_dxmt_m4c.archive_on)
                atomic_fetch_add(&fw_dxmt_m4c.pending, 1);
              atomic_fetch_add(&fw_dxmt_m4c.comp_misses, 1);
            } else {
              atomic_fetch_add(&fw_dxmt_m4c.fallbacks, 1);
            }
          }
          fw_dxmt_gate_build_end();
          finewine_shader_pipeline_end(fw_p, hit ? 1 : 0);
          [m4d release];
          if (pso) {
            params->ret_pso = (obj_handle_t)pso;
            params->ret_error = 0;
            [descriptor release];
            return STATUS_SUCCESS;
          }
        }
      }
    }
#endif
    fw_dxmt_archive_ensure_init(device);
    use_fw_archive = fw_dxmt_archive.on;
  }
  MTLPipelineOption options =
      info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  if (use_fw_archive) {
    struct finewine_shader_activity *fw_p =
        fw_game_compile_thread ? finewine_shader_pipeline_begin() : NULL;
    fw_dxmt_gate_build_begin();
    id<MTLComputePipelineState> pso = nil;
    bool hit = false;
    if (fw_dxmt_archive.lookup_archives.count > 0) {
      descriptor.binaryArchives = fw_dxmt_archive.lookup_archives;
      NSError *missErr = nil;
      pso = [device newComputePipelineStateWithDescriptor:descriptor
                                                  options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                               reflection:nil
                                                    error:&missErr];
      if (pso) {
        hit = true;
        atomic_fetch_add(&fw_dxmt_archive.hits, 1);
      }
      descriptor.binaryArchives = nil;
    }
    if (!pso) {
      FW_GAME_COMPILE(pso = [device newComputePipelineStateWithDescriptor:descriptor
                                                                  options:MTLPipelineOptionNone
                                                               reflection:nil
                                                                    error:&err]);
      if (pso && !err && fw_dxmt_archive.writer) {
        pthread_mutex_lock(&fw_dxmt_writer_lock);
        NSError *addErr = nil;
        if ([fw_dxmt_archive.writer addComputePipelineFunctionsWithDescriptor:descriptor error:&addErr] && !addErr) {
          atomic_fetch_add(&fw_dxmt_archive.pending, 1);
        }
        pthread_mutex_unlock(&fw_dxmt_writer_lock);
        atomic_fetch_add(&fw_dxmt_archive.misses, 1);
      }
    }
    fw_dxmt_gate_build_end();
    finewine_shader_pipeline_end(fw_p, hit ? 1 : 0);
    params->ret_pso = (obj_handle_t)pso;
    params->ret_error = (obj_handle_t)[err retain];
  } else {
    FW_GAME_COMPILE(params->ret_pso = (obj_handle_t)[device newComputePipelineStateWithDescriptor:descriptor
                                                                                         options:options
                                                                                      reflection:nil
                                                                                           error:&err]);
    params->ret_error = (obj_handle_t)[err retain];
    if (!err && info->binary_archive_for_serialization) {
      [(id<MTLBinaryArchive>)info->binary_archive_for_serialization addComputePipelineFunctionsWithDescriptor:descriptor
                                                                                                        error:&err];
    }
  }
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_blitCommandEncoder(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle blitCommandEncoder];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_computeCommandEncoder(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle
      computeCommandEncoderWithDispatchType:params->arg ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
  return STATUS_SUCCESS;
}

static MTLRenderPassDescriptor *
build_render_pass_descriptor(const struct WMTRenderPassInfo *info, int continuation, int suppress_resolve) {
  MTLRenderPassDescriptor *descriptor = [[MTLRenderPassDescriptor alloc] init];
  for (unsigned i = 0; i < 8; i++) {
    id<MTLTexture> tex = (id<MTLTexture>)info->colors[i].texture;
    descriptor.colorAttachments[i].clearColor = MTLClearColorMake(
        info->colors[i].clear_color.r, info->colors[i].clear_color.g, info->colors[i].clear_color.b,
        info->colors[i].clear_color.a
    );
    descriptor.colorAttachments[i].level = info->colors[i].level;
    descriptor.colorAttachments[i].slice = info->colors[i].slice;
    descriptor.colorAttachments[i].depthPlane = info->colors[i].depth_plane;
    descriptor.colorAttachments[i].texture = tex;
    descriptor.colorAttachments[i].loadAction =
        (continuation && tex) ? MTLLoadActionLoad : (MTLLoadAction)info->colors[i].load_action;
    MTLStoreAction sa = (MTLStoreAction)info->colors[i].store_action;
    id<MTLTexture> rtex = (id<MTLTexture>)info->colors[i].resolve_texture;
    if (suppress_resolve && tex) {
      sa = MTLStoreActionStore;
      rtex = nil;
    }
    descriptor.colorAttachments[i].storeAction = sa;
    descriptor.colorAttachments[i].resolveTexture = rtex;
    descriptor.colorAttachments[i].resolveLevel = info->colors[i].resolve_level;
    descriptor.colorAttachments[i].resolveSlice = info->colors[i].resolve_slice;
    descriptor.colorAttachments[i].resolveDepthPlane = info->colors[i].resolve_depth_plane;
  }

  if (info->depth.texture) {
    descriptor.depthAttachment.clearDepth = info->depth.clear_depth;
    descriptor.depthAttachment.depthPlane = info->depth.depth_plane;
    descriptor.depthAttachment.level = info->depth.level;
    descriptor.depthAttachment.slice = info->depth.slice;
    descriptor.depthAttachment.texture = (id<MTLTexture>)info->depth.texture;
    descriptor.depthAttachment.loadAction = continuation ? MTLLoadActionLoad : (MTLLoadAction)info->depth.load_action;
    descriptor.depthAttachment.storeAction =
        suppress_resolve ? MTLStoreActionStore : (MTLStoreAction)info->depth.store_action;
  }

  if (info->stencil.texture) {
    descriptor.stencilAttachment.clearStencil = info->stencil.clear_stencil;
    descriptor.stencilAttachment.depthPlane = info->stencil.depth_plane;
    descriptor.stencilAttachment.level = info->stencil.level;
    descriptor.stencilAttachment.slice = info->stencil.slice;
    descriptor.stencilAttachment.texture = (id<MTLTexture>)info->stencil.texture;
    descriptor.stencilAttachment.loadAction =
        continuation ? MTLLoadActionLoad : (MTLLoadAction)info->stencil.load_action;
    descriptor.stencilAttachment.storeAction =
        suppress_resolve ? MTLStoreActionStore : (MTLStoreAction)info->stencil.store_action;
  }

  descriptor.defaultRasterSampleCount = info->default_raster_sample_count;
  descriptor.renderTargetArrayLength = info->render_target_array_length;
  descriptor.renderTargetHeight = info->render_target_height;
  descriptor.renderTargetWidth = info->render_target_width;
  descriptor.visibilityResultBuffer = (id<MTLBuffer>)info->visibility_buffer;

  if (info->tile_height && info->tile_width) {
    descriptor.tileWidth = info->tile_width;
    descriptor.tileHeight = info->tile_height;
  }
  return descriptor;
}

static NTSTATUS
_MTLCommandBuffer_renderCommandEncoder(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  struct WMTRenderPassInfo *info = (struct WMTRenderPassInfo *)wmt_host_ptr((void *)params->arg);
  MTLRenderPassDescriptor *descriptor = build_render_pass_descriptor(info, 0, 0);
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle renderCommandEncoderWithDescriptor:descriptor];
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandEncoder_endEncoding(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  [(id<MTLCommandEncoder>)params->handle endEncoding];
  return STATUS_SUCCESS;
}

#ifndef DXMT_NO_PRIVATE_API

typedef NS_ENUM(NSUInteger, MTLLogicOperation) {
  MTLLogicOperationClear,
  MTLLogicOperationSet,
  MTLLogicOperationCopy,
  MTLLogicOperationCopyInverted,
  MTLLogicOperationNoop,
  MTLLogicOperationInvert,
  MTLLogicOperationAnd,
  MTLLogicOperationNand,
  MTLLogicOperationOr,
  MTLLogicOperationNor,
  MTLLogicOperationXor,
  MTLLogicOperationEquivalence,
  MTLLogicOperationAndReverse,
  MTLLogicOperationAndInverted,
  MTLLogicOperationOrReverse,
  MTLLogicOperationOrInverted,
};

@interface
MTLRenderPipelineDescriptor ()

- (void)setLogicOperationEnabled:(BOOL)enable;
- (void)setLogicOperation:(MTLLogicOperation)op;

@end

@interface
MTLMeshRenderPipelineDescriptor ()

- (void)setLogicOperationEnabled:(BOOL)enable;
- (void)setLogicOperation:(MTLLogicOperation)op;

@end

#endif

static NTSTATUS
_MTLDevice_newRenderPipelineState(void *obj) {
  struct unixcall_mtldevice_newrenderpso *params = obj;
  const struct WMTRenderPipelineInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLRenderPipelineDescriptor *descriptor = [[MTLRenderPipelineDescriptor alloc] init];

  for (unsigned i = 0; i < 8; i++) {
    descriptor.colorAttachments[i].pixelFormat = to_metal_pixel_format(info->colors[i].pixel_format);
    descriptor.colorAttachments[i].blendingEnabled = info->colors[i].blending_enabled;
    descriptor.colorAttachments[i].writeMask = (MTLColorWriteMask)info->colors[i].write_mask;

    descriptor.colorAttachments[i].alphaBlendOperation = (MTLBlendOperation)info->colors[i].alpha_blend_operation;
    descriptor.colorAttachments[i].rgbBlendOperation = (MTLBlendOperation)info->colors[i].rgb_blend_operation;

    descriptor.colorAttachments[i].sourceRGBBlendFactor = (MTLBlendFactor)info->colors[i].src_rgb_blend_factor;
    descriptor.colorAttachments[i].sourceAlphaBlendFactor = (MTLBlendFactor)info->colors[i].src_alpha_blend_factor;
    descriptor.colorAttachments[i].destinationRGBBlendFactor = (MTLBlendFactor)info->colors[i].dst_rgb_blend_factor;
    descriptor.colorAttachments[i].destinationAlphaBlendFactor = (MTLBlendFactor)info->colors[i].dst_alpha_blend_factor;
  }

  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_fragment_buffers & (1 << i))
      descriptor.fragmentBuffers[i].mutability = MTLMutabilityImmutable;
    if (info->immutable_vertex_buffers & (1 << i))
      descriptor.vertexBuffers[i].mutability = MTLMutabilityImmutable;
  }

#ifndef DXMT_NO_PRIVATE_API
  [descriptor setLogicOperationEnabled:info->logic_operation_enabled];
  [descriptor setLogicOperation:(MTLLogicOperation)info->logic_operation];
#endif
  descriptor.depthAttachmentPixelFormat = to_metal_pixel_format(info->depth_pixel_format);
  descriptor.stencilAttachmentPixelFormat = to_metal_pixel_format(info->stencil_pixel_format);
  descriptor.alphaToCoverageEnabled = info->alpha_to_coverage_enabled;
  descriptor.rasterizationEnabled = info->rasterization_enabled;
  descriptor.rasterSampleCount = info->raster_sample_count;
  descriptor.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)info->input_primitive_topology;
  descriptor.tessellationPartitionMode = (MTLTessellationPartitionMode)info->tessellation_partition_mode;
  descriptor.tessellationFactorStepFunction = (MTLTessellationFactorStepFunction)info->tessellation_factor_step;
  descriptor.tessellationOutputWindingOrder = (MTLWinding)info->tessellation_output_winding_order;
  descriptor.maxTessellationFactor = info->max_tessellation_factor;

  descriptor.vertexFunction = (id<MTLFunction>)info->vertex_function;
  descriptor.fragmentFunction = (id<MTLFunction>)info->fragment_function;
  descriptor.supportIndirectCommandBuffers = info->support_indirect_command_buffers;

  id<MTLDevice> device = (id<MTLDevice>)params->device;
  bool use_fw_archive = false;
  if (info->num_binary_archives_for_lookup && WMT_HOSTPTR(info->binary_archives_for_lookup.ptr)) {
    descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)WMT_HOSTPTR(info->binary_archives_for_lookup.ptr)
                                                    count:info->num_binary_archives_for_lookup];
  } else if (!info->fail_on_binary_archive_miss && !info->binary_archive_for_serialization) {
#if defined(MAC_OS_VERSION_26_0)
    if (@available(macOS 26.0, *)) {
      if (!info->logic_operation_enabled &&
          info->tessellation_partition_mode == 0 &&
          fw_dxmt_m4c_ensure_init(device)) {
        id<MTLFunction> vs_fn = (id<MTLFunction>)info->vertex_function;
        id<MTLFunction> fs_fn = (id<MTLFunction>)info->fragment_function;
        MTL4FunctionDescriptor *vsDesc = wmt4_fn_desc_from_func(vs_fn);
        MTL4FunctionDescriptor *fsDesc = fs_fn ? wmt4_fn_desc_from_func(fs_fn) : nil;
        if (vsDesc && (!fs_fn || fsDesc)) {
          MTL4RenderPipelineDescriptor *exactDesc = [[MTL4RenderPipelineDescriptor alloc] init];
          exactDesc.vertexFunctionDescriptor = vsDesc;
          exactDesc.fragmentFunctionDescriptor = fsDesc;
          exactDesc.rasterSampleCount = info->raster_sample_count;
          exactDesc.alphaToCoverageState = info->alpha_to_coverage_enabled
                                               ? MTL4AlphaToCoverageStateEnabled
                                               : MTL4AlphaToCoverageStateDisabled;
          exactDesc.rasterizationEnabled = info->rasterization_enabled;
          exactDesc.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)info->input_primitive_topology;
          exactDesc.supportIndirectCommandBuffers = info->support_indirect_command_buffers
                                                        ? MTL4IndirectCommandBufferSupportStateEnabled
                                                        : MTL4IndirectCommandBufferSupportStateDisabled;
          for (unsigned i = 0; i < 8; i++) {
            MTLPixelFormat pf = to_metal_pixel_format(info->colors[i].pixel_format);
            if (pf == MTLPixelFormatInvalid)
              continue;
            exactDesc.colorAttachments[i].pixelFormat = pf;
            exactDesc.colorAttachments[i].blendingState = info->colors[i].blending_enabled
                                                              ? MTL4BlendStateEnabled
                                                              : MTL4BlendStateDisabled;
            exactDesc.colorAttachments[i].writeMask = (MTLColorWriteMask)info->colors[i].write_mask;
            exactDesc.colorAttachments[i].alphaBlendOperation = (MTLBlendOperation)info->colors[i].alpha_blend_operation;
            exactDesc.colorAttachments[i].rgbBlendOperation = (MTLBlendOperation)info->colors[i].rgb_blend_operation;
            exactDesc.colorAttachments[i].sourceRGBBlendFactor = (MTLBlendFactor)info->colors[i].src_rgb_blend_factor;
            exactDesc.colorAttachments[i].sourceAlphaBlendFactor = (MTLBlendFactor)info->colors[i].src_alpha_blend_factor;
            exactDesc.colorAttachments[i].destinationRGBBlendFactor = (MTLBlendFactor)info->colors[i].dst_rgb_blend_factor;
            exactDesc.colorAttachments[i].destinationAlphaBlendFactor = (MTLBlendFactor)info->colors[i].dst_alpha_blend_factor;
          }

          struct finewine_shader_activity *fw_p =
              fw_game_compile_thread ? finewine_shader_pipeline_begin() : NULL;
          fw_dxmt_gate_build_begin();
          id<MTLRenderPipelineState> pso = nil;
          bool hit = false;

          /* Step 1: only use unspecialized base for rasterized pipelines with a fragment shader.
           * Non-rasterized (SO/marshal) and depth-only passes have no color blend state to specialize
           * and hit .mtl4archive cleanly with exactDesc. */
          bool use_unspec = (info->rasterization_enabled && fs_fn != nil);
          NSString *baseKey = nil;
          id<MTLRenderPipelineState> basePSO = nil;
          bool had_cached = false;
          if (use_unspec) {
            baseKey = [NSString stringWithFormat:@"%p:%p:%u:%u:%u:%u:%u",
                       vs_fn, fs_fn,
                       (unsigned)info->raster_sample_count,
                       (unsigned)(info->alpha_to_coverage_enabled ? 1 : 0),
                       (unsigned)(info->rasterization_enabled ? 1 : 0),
                       (unsigned)info->input_primitive_topology,
                       (unsigned)(info->support_indirect_command_buffers ? 1 : 0)];
            pthread_mutex_lock(&fw_dxmt_m4c_base_lock);
            WMT4BasePSOEntry *cached = [fw_dxmt_m4c.base_cache objectForKey:baseKey];
            if (cached && cached.basePSO) {
              basePSO = [cached.basePSO retain];
              had_cached = true;
            }
            pthread_mutex_unlock(&fw_dxmt_m4c_base_lock);
            if (had_cached) {
              atomic_fetch_add(&fw_dxmt_m4c.base_cache_hits, 1);
              hit = true;
            }
          }

          /* Step 2: check archives (unspecialized base first if use_unspec, then exact match). */
          MTL4RenderPipelineDescriptor *baseDesc = nil;
          if (!basePSO && fw_dxmt_m4c.lookup_archives.count > 0) {
            if (use_unspec) {
              baseDesc = [[MTL4RenderPipelineDescriptor alloc] init];
              baseDesc.vertexFunctionDescriptor = vsDesc;
              baseDesc.fragmentFunctionDescriptor = fsDesc;
              baseDesc.rasterSampleCount = info->raster_sample_count;
              baseDesc.alphaToCoverageState = exactDesc.alphaToCoverageState;
              baseDesc.rasterizationEnabled = info->rasterization_enabled;
              baseDesc.inputPrimitiveTopology = exactDesc.inputPrimitiveTopology;
              baseDesc.supportIndirectCommandBuffers = exactDesc.supportIndirectCommandBuffers;
              for (unsigned i = 0; i < 8; i++) {
                baseDesc.colorAttachments[i].pixelFormat = MTLPixelFormatUnspecialized;
                baseDesc.colorAttachments[i].blendingState = MTL4BlendStateUnspecialized;
                baseDesc.colorAttachments[i].sourceRGBBlendFactor = MTLBlendFactorUnspecialized;
                baseDesc.colorAttachments[i].destinationRGBBlendFactor = MTLBlendFactorUnspecialized;
                baseDesc.colorAttachments[i].rgbBlendOperation = MTLBlendOperationUnspecialized;
                baseDesc.colorAttachments[i].sourceAlphaBlendFactor = MTLBlendFactorUnspecialized;
                baseDesc.colorAttachments[i].destinationAlphaBlendFactor = MTLBlendFactorUnspecialized;
                baseDesc.colorAttachments[i].alphaBlendOperation = MTLBlendOperationUnspecialized;
                baseDesc.colorAttachments[i].writeMask = MTLColorWriteMaskUnspecialized;
              }
              for (id<MTL4Archive> arch in fw_dxmt_m4c.lookup_archives) {
                NSError *missErr = nil;
                basePSO = [arch newRenderPipelineStateWithDescriptor:baseDesc error:&missErr];
                if (basePSO) {
                  atomic_fetch_add(&fw_dxmt_m4c.archive_base_hits, 1);
                  hit = true;
                  break;
                }
              }
            }
            if (!basePSO) {
              for (id<MTL4Archive> arch in fw_dxmt_m4c.lookup_archives) {
                NSError *missErr = nil;
                pso = [arch newRenderPipelineStateWithDescriptor:exactDesc error:&missErr];
                if (pso) {
                  atomic_fetch_add(&fw_dxmt_m4c.exact_hits, 1);
                  hit = true;
                  break;
                }
              }
            }
          }

          /* Step 3: compile unspecialized base (or exactDesc for non-rasterized/depth-only) via base_compiler. */
          if (!pso && !basePSO) {
            if (use_unspec) {
              if (!baseDesc) {
                baseDesc = [[MTL4RenderPipelineDescriptor alloc] init];
                baseDesc.vertexFunctionDescriptor = vsDesc;
                baseDesc.fragmentFunctionDescriptor = fsDesc;
                baseDesc.rasterSampleCount = info->raster_sample_count;
                baseDesc.alphaToCoverageState = exactDesc.alphaToCoverageState;
                baseDesc.rasterizationEnabled = info->rasterization_enabled;
                baseDesc.inputPrimitiveTopology = exactDesc.inputPrimitiveTopology;
                baseDesc.supportIndirectCommandBuffers = exactDesc.supportIndirectCommandBuffers;
                for (unsigned i = 0; i < 8; i++) {
                  baseDesc.colorAttachments[i].pixelFormat = MTLPixelFormatUnspecialized;
                  baseDesc.colorAttachments[i].blendingState = MTL4BlendStateUnspecialized;
                  baseDesc.colorAttachments[i].sourceRGBBlendFactor = MTLBlendFactorUnspecialized;
                  baseDesc.colorAttachments[i].destinationRGBBlendFactor = MTLBlendFactorUnspecialized;
                  baseDesc.colorAttachments[i].rgbBlendOperation = MTLBlendOperationUnspecialized;
                  baseDesc.colorAttachments[i].sourceAlphaBlendFactor = MTLBlendFactorUnspecialized;
                  baseDesc.colorAttachments[i].destinationAlphaBlendFactor = MTLBlendFactorUnspecialized;
                  baseDesc.colorAttachments[i].alphaBlendOperation = MTLBlendOperationUnspecialized;
                  baseDesc.colorAttachments[i].writeMask = MTLColorWriteMaskUnspecialized;
                }
              }
              uint64_t t0 = fw_dxmt_now_ns();
              NSError *berr = nil;
              FW_GAME_COMPILE(basePSO = [fw_dxmt_m4c.base_compiler newRenderPipelineStateWithDescriptor:baseDesc
                                                                                   compilerTaskOptions:nil
                                                                                                 error:&berr]);
              uint64_t dt = fw_dxmt_now_ns() - t0;
              if (basePSO && !berr) {
                atomic_fetch_add(&fw_dxmt_m4c.base_compile_ns, dt);
                atomic_fetch_add(&fw_dxmt_m4c.base_misses, 1);
                if (fw_dxmt_m4c.trace && dt >= 5000000ull) {
                  WMT4FuncMeta *vm = objc_getAssociatedObject(vs_fn, &g_wmt4_fn_meta_key);
                  WMT4FuncMeta *fm = fs_fn ? objc_getAssociatedObject(fs_fn, &g_wmt4_fn_meta_key) : nil;
                  fprintf(stderr, "dxmt-m4c: slowBase vs=%s fs=%s dt=%.2fms\n",
                          vm && vm.name ? [vm.name UTF8String] : "nil",
                          fm && fm.name ? [fm.name UTF8String] : "nil",
                          (double)dt / 1e6);
                  fflush(stderr);
                }
                if (fw_dxmt_m4c.archive_on)
                  atomic_fetch_add(&fw_dxmt_m4c.pending, 1);
              }
            } else {
              uint64_t t0 = fw_dxmt_now_ns();
              NSError *eerr = nil;
              FW_GAME_COMPILE(pso = [fw_dxmt_m4c.base_compiler newRenderPipelineStateWithDescriptor:exactDesc
                                                                               compilerTaskOptions:nil
                                                                                             error:&eerr]);
              uint64_t dt = fw_dxmt_now_ns() - t0;
              if (pso && !eerr) {
                atomic_fetch_add(&fw_dxmt_m4c.base_compile_ns, dt);
                atomic_fetch_add(&fw_dxmt_m4c.base_misses, 1);
                if (fw_dxmt_m4c.archive_on)
                  atomic_fetch_add(&fw_dxmt_m4c.pending, 1);
              }
            }
          }

          /* Cache newly acquired basePSO (from archive or compile) for subsequent variants. */
          if (use_unspec && basePSO && !had_cached) {
            pthread_mutex_lock(&fw_dxmt_m4c_base_lock);
            WMT4BasePSOEntry *existing = [fw_dxmt_m4c.base_cache objectForKey:baseKey];
            if (existing && existing.basePSO) {
              [basePSO release];
              basePSO = [existing.basePSO retain];
            } else if (fw_dxmt_m4c.base_cache.count < WMT4_BASE_CACHE_MAX) {
              WMT4BasePSOEntry *e = [[WMT4BasePSOEntry alloc] init];
              e.vsFunc = vs_fn;
              e.fsFunc = fs_fn;
              e.basePSO = basePSO;
              [fw_dxmt_m4c.base_cache setObject:e forKey:baseKey];
              [e release];
            }
            pthread_mutex_unlock(&fw_dxmt_m4c_base_lock);
          }

          /* Step 4: specialize exact (pixelFormat, blend, writeMask) variant (~0.04-0.25 ms). */
          if (!pso && basePSO) {
            uint64_t t0 = fw_dxmt_now_ns();
            NSError *serr = nil;
            pso = [fw_dxmt_m4c.spec_compiler newRenderPipelineStateBySpecializationWithDescriptor:exactDesc
                                                                                         pipeline:basePSO
                                                                                            error:&serr];
            uint64_t dt = fw_dxmt_now_ns() - t0;
            if (pso && !serr) {
              atomic_fetch_add(&fw_dxmt_m4c.spec_compile_ns, dt);
              atomic_fetch_add(&fw_dxmt_m4c.spec_count, 1);
            } else {
              pso = nil;
            }
          }

          if (!pso)
            atomic_fetch_add(&fw_dxmt_m4c.fallbacks, 1);

          [basePSO release];
          [baseDesc release];
          [exactDesc release];
          [vsDesc release];
          [fsDesc release];
          fw_dxmt_gate_build_end();
          finewine_shader_pipeline_end(fw_p, hit ? 1 : 0);

          if (pso) {
            params->ret_pso = (obj_handle_t)pso;
            params->ret_error = 0;
            [descriptor release];
            return STATUS_SUCCESS;
          }
        } else {
          [vsDesc release];
          [fsDesc release];
        }
      }
    }
#endif
    fw_dxmt_archive_ensure_init(device);
    use_fw_archive = fw_dxmt_archive.on;
  }
  NSError *err = NULL;
  MTLPipelineOption options =
      info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  if (use_fw_archive) {
    struct finewine_shader_activity *fw_p =
        fw_game_compile_thread ? finewine_shader_pipeline_begin() : NULL;
    fw_dxmt_gate_build_begin();
    id<MTLRenderPipelineState> pso = nil;
    bool hit = false;
    if (fw_dxmt_archive.lookup_archives.count > 0) {
      descriptor.binaryArchives = fw_dxmt_archive.lookup_archives;
      NSError *missErr = nil;
      pso = [device newRenderPipelineStateWithDescriptor:descriptor
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&missErr];
      if (pso) {
        hit = true;
        atomic_fetch_add(&fw_dxmt_archive.hits, 1);
      }
      descriptor.binaryArchives = nil;
    }
    if (!pso) {
      FW_GAME_COMPILE(pso = [device newRenderPipelineStateWithDescriptor:descriptor
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&err]);
      if (pso && !err && fw_dxmt_archive.writer) {
        pthread_mutex_lock(&fw_dxmt_writer_lock);
        NSError *addErr = nil;
        if ([fw_dxmt_archive.writer addRenderPipelineFunctionsWithDescriptor:descriptor error:&addErr] && !addErr) {
          atomic_fetch_add(&fw_dxmt_archive.pending, 1);
        }
        pthread_mutex_unlock(&fw_dxmt_writer_lock);
        atomic_fetch_add(&fw_dxmt_archive.misses, 1);
      }
    }
    fw_dxmt_gate_build_end();
    finewine_shader_pipeline_end(fw_p, hit ? 1 : 0);
    params->ret_pso = (obj_handle_t)pso;
    params->ret_error = (obj_handle_t)[err retain];
  } else {
    FW_GAME_COMPILE(params->ret_pso = (obj_handle_t)[device
                                                         newRenderPipelineStateWithDescriptor:descriptor
                                                                                      options:options
                                                                                   reflection:nil
                                                                                        error:&err]);
    params->ret_error = (obj_handle_t)[err retain];
    if (!err && info->binary_archive_for_serialization) {
      [(id<MTLBinaryArchive>)info->binary_archive_for_serialization addRenderPipelineFunctionsWithDescriptor:descriptor
                                                                                                       error:&err];
    }
  }
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newMeshRenderPipelineState(void *obj) {
  struct unixcall_mtldevice_newmeshrenderpso *params = obj;
  const struct WMTMeshRenderPipelineInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLMeshRenderPipelineDescriptor *descriptor = [[MTLMeshRenderPipelineDescriptor alloc] init];

  for (unsigned i = 0; i < 8; i++) {
    descriptor.colorAttachments[i].pixelFormat = to_metal_pixel_format(info->colors[i].pixel_format);
    descriptor.colorAttachments[i].blendingEnabled = info->colors[i].blending_enabled;
    descriptor.colorAttachments[i].writeMask = (MTLColorWriteMask)info->colors[i].write_mask;

    descriptor.colorAttachments[i].alphaBlendOperation = (MTLBlendOperation)info->colors[i].alpha_blend_operation;
    descriptor.colorAttachments[i].rgbBlendOperation = (MTLBlendOperation)info->colors[i].rgb_blend_operation;

    descriptor.colorAttachments[i].sourceRGBBlendFactor = (MTLBlendFactor)info->colors[i].src_rgb_blend_factor;
    descriptor.colorAttachments[i].sourceAlphaBlendFactor = (MTLBlendFactor)info->colors[i].src_alpha_blend_factor;
    descriptor.colorAttachments[i].destinationRGBBlendFactor = (MTLBlendFactor)info->colors[i].dst_rgb_blend_factor;
    descriptor.colorAttachments[i].destinationAlphaBlendFactor = (MTLBlendFactor)info->colors[i].dst_alpha_blend_factor;
  }

  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_fragment_buffers & (1 << i))
      descriptor.fragmentBuffers[i].mutability = MTLMutabilityImmutable;
    if (info->immutable_mesh_buffers & (1 << i))
      descriptor.meshBuffers[i].mutability = MTLMutabilityImmutable;
    if (info->immutable_object_buffers & (1 << i))
      descriptor.objectBuffers[i].mutability = MTLMutabilityImmutable;
  }

#ifndef DXMT_NO_PRIVATE_API
  [descriptor setLogicOperationEnabled:info->logic_operation_enabled];
  [descriptor setLogicOperation:(MTLLogicOperation)info->logic_operation];
#endif
  descriptor.depthAttachmentPixelFormat = to_metal_pixel_format(info->depth_pixel_format);
  descriptor.stencilAttachmentPixelFormat = to_metal_pixel_format(info->stencil_pixel_format);
  descriptor.alphaToCoverageEnabled = info->alpha_to_coverage_enabled;
  descriptor.rasterizationEnabled = info->rasterization_enabled;
  descriptor.rasterSampleCount = info->raster_sample_count;

  descriptor.objectFunction = (id<MTLFunction>)info->object_function;
  descriptor.meshFunction = (id<MTLFunction>)info->mesh_function;
  descriptor.fragmentFunction = (id<MTLFunction>)info->fragment_function;
  descriptor.payloadMemoryLength = info->payload_memory_length;

  descriptor.meshThreadgroupSizeIsMultipleOfThreadExecutionWidth = info->mesh_tgsize_is_multiple_of_sgwidth;
  descriptor.objectThreadgroupSizeIsMultipleOfThreadExecutionWidth = info->object_tgsize_is_multiple_of_sgwidth;
  descriptor.supportIndirectCommandBuffers = info->support_indirect_command_buffers;

  id<MTLDevice> device = (id<MTLDevice>)params->device;
  MTLPipelineOption options = MTLPipelineOptionNone;
  bool use_fw_archive = false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    if (info->num_binary_archives_for_lookup && WMT_HOSTPTR(info->binary_archives_for_lookup.ptr)) {
      descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)WMT_HOSTPTR(info->binary_archives_for_lookup.ptr)
                                                      count:info->num_binary_archives_for_lookup];
    } else if (!info->fail_on_binary_archive_miss && !info->binary_archive_for_serialization) {
      fw_dxmt_archive_ensure_init(device);
      use_fw_archive = fw_dxmt_archive.on;
    }
    options = info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  }
#endif
  NSError *err = NULL;
  if (use_fw_archive) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15, *)) {
      struct finewine_shader_activity *fw_p =
          fw_game_compile_thread ? finewine_shader_pipeline_begin() : NULL;
      fw_dxmt_gate_build_begin();
      id<MTLRenderPipelineState> pso = nil;
      bool hit = false;
      if (fw_dxmt_archive.lookup_archives.count > 0) {
        descriptor.binaryArchives = fw_dxmt_archive.lookup_archives;
        NSError *missErr = nil;
        pso = [device newRenderPipelineStateWithMeshDescriptor:descriptor
                                                       options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                    reflection:nil
                                                         error:&missErr];
        if (pso) {
          hit = true;
          atomic_fetch_add(&fw_dxmt_archive.hits, 1);
        }
        descriptor.binaryArchives = nil;
      }
      if (!pso) {
        FW_GAME_COMPILE(pso = [device newRenderPipelineStateWithMeshDescriptor:descriptor
                                                                       options:MTLPipelineOptionNone
                                                                    reflection:nil
                                                                         error:&err]);
        if (pso && !err && fw_dxmt_archive.writer) {
          pthread_mutex_lock(&fw_dxmt_writer_lock);
          NSError *addErr = nil;
          if ([fw_dxmt_archive.writer addMeshRenderPipelineFunctionsWithDescriptor:descriptor error:&addErr] && !addErr) {
            atomic_fetch_add(&fw_dxmt_archive.pending, 1);
          }
          pthread_mutex_unlock(&fw_dxmt_writer_lock);
          atomic_fetch_add(&fw_dxmt_archive.misses, 1);
        }
      }
      fw_dxmt_gate_build_end();
      finewine_shader_pipeline_end(fw_p, hit ? 1 : 0);
      params->ret_pso = (obj_handle_t)pso;
      params->ret_error = (obj_handle_t)[err retain];
    }
#endif
  } else {
    FW_GAME_COMPILE(params->ret_pso = (obj_handle_t)[device
                                                         newRenderPipelineStateWithMeshDescriptor:descriptor
                                                                                          options:options
                                                                                       reflection:nil
                                                                                            error:&err]);
    params->ret_error = (obj_handle_t)[err retain];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15, *)) {
      if (!err && info->binary_archive_for_serialization) {
        [(id<MTLBinaryArchive>)info->binary_archive_for_serialization
            addMeshRenderPipelineFunctionsWithDescriptor:descriptor
                                                   error:&err];
      }
    }
#endif
  }
  [descriptor release];
  return STATUS_SUCCESS;
}

static void
encode_blit_commands(id<MTLBlitCommandEncoder> encoder, const struct wmtcmd_base *next) {
  while (next) {
    switch ((enum WMTBlitCommandType)next->type) {
    default:
      assert(!next->type && "unhandled blit command type");
      break;
    case WMTBlitCommandCopyFromBufferToBuffer: {
      struct wmtcmd_blit_copy_from_buffer_to_buffer *body = (struct wmtcmd_blit_copy_from_buffer_to_buffer *)next;
      [encoder copyFromBuffer:(id<MTLBuffer>)body->src
                 sourceOffset:body->src_offset
                     toBuffer:(id<MTLBuffer>)body->dst
            destinationOffset:body->dst_offset
                         size:body->copy_length];
      break;
    }
    case WMTBlitCommandCopyFromBufferToTexture: {
      struct wmtcmd_blit_copy_from_buffer_to_texture *body = (struct wmtcmd_blit_copy_from_buffer_to_texture *)next;
      [encoder copyFromBuffer:(id<MTLBuffer>)body->src
                 sourceOffset:body->src_offset
            sourceBytesPerRow:body->bytes_per_row
          sourceBytesPerImage:body->bytes_per_image
                   sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                    toTexture:(id<MTLTexture>)body->dst
             destinationSlice:body->slice
             destinationLevel:body->level
            destinationOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)];
      break;
    }
    case WMTBlitCommandCopyFromBufferToTextureWithBlitOption: {
      struct wmtcmd_blit_copy_from_buffer_to_texture_withblitoption *body =
          (struct wmtcmd_blit_copy_from_buffer_to_texture_withblitoption *)next;
      [encoder copyFromBuffer:(id<MTLBuffer>)body->src
                 sourceOffset:body->src_offset
            sourceBytesPerRow:body->bytes_per_row
          sourceBytesPerImage:body->bytes_per_image
                   sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                    toTexture:(id<MTLTexture>)body->dst
             destinationSlice:body->slice
             destinationLevel:body->level
            destinationOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                      options:(MTLBlitOption)body->options];
      break;
    }
    case WMTBlitCommandCopyFromTextureToBuffer: {
      struct wmtcmd_blit_copy_from_texture_to_buffer *body = (struct wmtcmd_blit_copy_from_texture_to_buffer *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src
                       sourceSlice:body->slice
                       sourceLevel:body->level
                      sourceOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                        sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                          toBuffer:(id<MTLBuffer>)body->dst
                 destinationOffset:body->offset
            destinationBytesPerRow:body->bytes_per_row
          destinationBytesPerImage:body->bytes_per_image];
      break;
    }
    case WMTBlitCommandCopyFromTextureToBufferWithBlitOption: {
      struct wmtcmd_blit_copy_from_texture_to_buffer_withblitoption *body =
          (struct wmtcmd_blit_copy_from_texture_to_buffer_withblitoption *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src
                       sourceSlice:body->slice
                       sourceLevel:body->level
                      sourceOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                        sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                          toBuffer:(id<MTLBuffer>)body->dst
                 destinationOffset:body->offset
            destinationBytesPerRow:body->bytes_per_row
          destinationBytesPerImage:body->bytes_per_image
                           options:(MTLBlitOption)body->options];
      break;
    }
    case WMTBlitCommandCopyFromTextureToTexture: {
      struct wmtcmd_blit_copy_from_texture_to_texture *body = (struct wmtcmd_blit_copy_from_texture_to_texture *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src
                   sourceSlice:body->src_slice
                   sourceLevel:body->src_level
                  sourceOrigin:MTLOriginMake(body->src_origin.x, body->src_origin.y, body->src_origin.z)
                    sourceSize:MTLSizeMake(body->src_size.width, body->src_size.height, body->src_size.depth)
                     toTexture:(id<MTLTexture>)body->dst
              destinationSlice:body->dst_slice
              destinationLevel:body->dst_level
             destinationOrigin:MTLOriginMake(body->dst_origin.x, body->dst_origin.y, body->dst_origin.z)];
      break;
    }
    case WMTBlitCommandGenerateMipmaps: {
      struct wmtcmd_blit_generate_mipmaps *body = (struct wmtcmd_blit_generate_mipmaps *)next;
      [encoder generateMipmapsForTexture:(id<MTLTexture>)body->texture];
      break;
    }
    case WMTBlitCommandUpdateFence: {
      struct wmtcmd_blit_fence_op *body = (struct wmtcmd_blit_fence_op *)next;
      [encoder updateFence:(id<MTLFence>)body->fence];
      break;
    }
    case WMTBlitCommandWaitForFence: {
      struct wmtcmd_blit_fence_op *body = (struct wmtcmd_blit_fence_op *)next;
      [encoder waitForFence:(id<MTLFence>)body->fence];
      break;
    }
    case WMTBlitCommandFillBuffer: {
      struct wmtcmd_blit_fillbuffer *body = (struct wmtcmd_blit_fillbuffer *)next;
      [encoder fillBuffer:(id<MTLBuffer>)body->buffer range:NSMakeRange(body->offset, body->length) value:body->value];
      break;
    }
    case WMTBlitCommandResolveCounters: {
      struct wmtcmd_blit_resolvecounters *body = (struct wmtcmd_blit_resolvecounters *)next;
      [encoder resolveCounters:(id<MTLCounterSampleBuffer>)body->sample_buffer
                       inRange:NSMakeRange(body->start, body->len)
             destinationBuffer:(id<MTLBuffer>)body->dst_buffer
             destinationOffset:body->dst_offset];
      break;
    }
    case WMTBlitCommandResetCommandsInBuffer: {
      struct wmtcmd_blit_resetcommands *body = (struct wmtcmd_blit_resetcommands *)next;
      [encoder resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                           withRange:NSMakeRange(body->location, body->length)];
      break;
    }
    case WMTBlitCommandCopyTexture: {
      struct wmtcmd_blit_copy_texture *body = (struct wmtcmd_blit_copy_texture *)next;
      [encoder copyFromTexture:(id<MTLTexture>)body->src toTexture:(id<MTLTexture>)body->dst];
      break;
    }
    }

    next = WMT_HOSTPTR(next->next.ptr);
  }
}

static NTSTATUS
_MTLBlitCommandEncoder_encodeCommands(void *obj) {
  struct unixcall_generic_obj_cmd_noret *params = obj;
  encode_blit_commands((id<MTLBlitCommandEncoder>)params->encoder, WMT_HOSTPTR(params->cmd_head.ptr));
  return STATUS_SUCCESS;
}

static void
encode_compute_commands(id<MTLComputeCommandEncoder> encoder, const struct wmtcmd_base *next) {
  MTLSize threadgroup_size = {0, 0, 0};
  while (next) {
    switch ((enum WMTComputeCommandType)next->type) {
    default:
      assert(!next->type && "unhandled compute command type");
      break;
    case WMTComputeCommandDispatch: {
      struct wmtcmd_compute_dispatch *body = (struct wmtcmd_compute_dispatch *)next;
      [encoder dispatchThreadgroups:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
              threadsPerThreadgroup:threadgroup_size];
      break;
    }
    case WMTComputeCommandDispatchThreads: {
      struct wmtcmd_compute_dispatch *body = (struct wmtcmd_compute_dispatch *)next;
      [encoder dispatchThreads:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
          threadsPerThreadgroup:threadgroup_size];
      break;
    }
    case WMTComputeCommandDispatchIndirect: {
      struct wmtcmd_compute_dispatch_indirect *body = (struct wmtcmd_compute_dispatch_indirect *)next;
      [encoder dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                                 indirectBufferOffset:body->indirect_args_offset
                                threadsPerThreadgroup:threadgroup_size];
      break;
    }
    case WMTComputeCommandSetPSO: {
      struct wmtcmd_compute_setpso *body = (struct wmtcmd_compute_setpso *)next;
      [encoder setComputePipelineState:(id<MTLComputePipelineState>)body->pso];
      threadgroup_size.width = body->threadgroup_size.width;
      threadgroup_size.height = body->threadgroup_size.height;
      threadgroup_size.depth = body->threadgroup_size.depth;
      break;
    }
    case WMTComputeCommandSetBuffer: {
      struct wmtcmd_compute_setbuffer *body = (struct wmtcmd_compute_setbuffer *)next;
      [encoder setBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
      break;
    }
    case WMTComputeCommandSetBufferOffset: {
      struct wmtcmd_compute_setbufferoffset *body = (struct wmtcmd_compute_setbufferoffset *)next;
      [encoder setBufferOffset:body->offset atIndex:body->index];
      break;
    }
    case WMTComputeCommandUseResource: {
      struct wmtcmd_compute_useresource *body = (struct wmtcmd_compute_useresource *)next;
      [encoder useResource:(id<MTLResource>)body->resource usage:(MTLResourceUsage)body->usage];
      break;
    }
    case WMTComputeCommandSetBytes: {
      struct wmtcmd_compute_setbytes *body = (struct wmtcmd_compute_setbytes *)next;
      [encoder setBytes:WMT_HOSTPTR(body->bytes.ptr) length:body->length atIndex:body->index];
      break;
    }
    case WMTComputeCommandSetTexture: {
      struct wmtcmd_compute_settexture *body = (struct wmtcmd_compute_settexture *)next;
      [encoder setTexture:(id<MTLTexture>)body->texture atIndex:body->index];
      break;
    }
    case WMTComputeCommandUpdateFence: {
      struct wmtcmd_compute_fence_op *body = (struct wmtcmd_compute_fence_op *)next;
      [encoder updateFence:(id<MTLFence>)body->fence];
      break;
    }
    case WMTComputeCommandWaitForFence: {
      struct wmtcmd_compute_fence_op *body = (struct wmtcmd_compute_fence_op *)next;
      [encoder waitForFence:(id<MTLFence>)body->fence];
      break;
    }
    case WMTComputeCommandMemoryBarrier: {
      struct wmtcmd_compute_memory_barrier *body = (struct wmtcmd_compute_memory_barrier *)next;
      [encoder memoryBarrierWithScope:(MTLBarrierScope)body->scope];
      break;
    }    
    case WMTComputeCommandExecuteCommandsInBuffer: {
      struct wmtcmd_compute_executecommands *body = (struct wmtcmd_compute_executecommands *)next;
      [encoder executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                             withRange:NSMakeRange(body->location, body->length)];
      break;
    }
    }

    next = WMT_HOSTPTR(next->next.ptr);
  }
}

static NTSTATUS
_MTLComputeCommandEncoder_encodeCommands(void *obj) {
  struct unixcall_generic_obj_cmd_noret *params = obj;
  encode_compute_commands((id<MTLComputeCommandEncoder>)params->encoder, WMT_HOSTPTR(params->cmd_head.ptr));
  return STATUS_SUCCESS;
}

struct mtl_use_resource_entry {
  id<MTLResource> resource;
  MTLResourceUsage usage;
  MTLRenderStages stages;
};

struct mtl_render_state_shadow {
  uint32_t vbuf_mask, fbuf_mask, fbytes_mask, mbuf_mask, obuf_mask, ftex_mask;
  id<MTLBuffer> vbuf[31], fbuf[31], mbuf[31], obuf[31];
  uint64_t voff[31], foff[31], moff[31], ooff[31];
  const void *fbytes_ptr[31];
  uint64_t fbytes_len[31];
  id<MTLTexture> ftex[31];
  id<MTLRenderPipelineState> pso;
  id<MTLDepthStencilState> dss;
  uint8_t has_dss, has_stencil_ref, stencil_ref, has_raster;
  uint8_t fill_mode, cull_mode, depth_clip_mode, winding;
  float depth_bias, slope_scale, depth_bias_clamp;
  uint8_t has_viewports, has_single_viewport, has_scissors, has_single_scissor;
  uint32_t viewport_count, scissor_count;
  const MTLViewport *viewports_ptr;
  MTLViewport single_viewport;
  const MTLScissorRect *scissors_ptr;
  MTLScissorRect single_scissor;
  uint8_t has_blend, has_vis;
  float blend_r, blend_g, blend_b, blend_a;
  uint32_t vis_mode;
  uint64_t vis_offset;
  uint8_t track_use_resources;
  struct mtl_use_resource_entry use_res_inline[32];
  struct mtl_use_resource_entry *use_res_heap;
  uint32_t use_res_count;
  uint32_t use_res_cap;
};

static void
render_state_shadow_record_use_resource(
    struct mtl_render_state_shadow *s, id<MTLResource> resource, MTLResourceUsage usage, MTLRenderStages stages
) {
  if (!s || !s->track_use_resources || !resource)
    return;
  struct mtl_use_resource_entry *arr = s->use_res_heap ? s->use_res_heap : s->use_res_inline;
  for (uint32_t i = 0; i < s->use_res_count; i++) {
    if (arr[i].resource == resource) {
      arr[i].usage |= usage;
      arr[i].stages |= stages;
      return;
    }
  }
  if (s->use_res_count < 32 && !s->use_res_heap) {
    s->use_res_inline[s->use_res_count++] = (struct mtl_use_resource_entry){resource, usage, stages};
    return;
  }
  if (!s->use_res_heap) {
    uint32_t new_cap = 64;
    struct mtl_use_resource_entry *heap = malloc(sizeof(*heap) * new_cap);
    if (!heap)
      return;
    memcpy(heap, s->use_res_inline, sizeof(s->use_res_inline));
    s->use_res_heap = heap;
    s->use_res_cap = new_cap;
  } else if (s->use_res_count >= s->use_res_cap) {
    uint32_t new_cap = s->use_res_cap * 2;
    struct mtl_use_resource_entry *heap = realloc(s->use_res_heap, sizeof(*heap) * new_cap);
    if (!heap)
      return;
    s->use_res_heap = heap;
    s->use_res_cap = new_cap;
  }
  s->use_res_heap[s->use_res_count++] = (struct mtl_use_resource_entry){resource, usage, stages};
}

static void
render_state_shadow_free(struct mtl_render_state_shadow *s) {
  if (s && s->use_res_heap) {
    free(s->use_res_heap);
    s->use_res_heap = NULL;
    s->use_res_cap = 0;
  }
}

static bool malt_present_trace_enabled(void);

static void
replay_render_state_shadow(id<MTLRenderCommandEncoder> encoder, const struct mtl_render_state_shadow *s) {
  const struct mtl_use_resource_entry *res_arr = s->use_res_heap ? s->use_res_heap : s->use_res_inline;
  for (uint32_t i = 0; i < s->use_res_count; i++) {
    [encoder useResource:res_arr[i].resource usage:res_arr[i].usage stages:res_arr[i].stages];
  }
  for (uint32_t i = 0; i < 31; i++) {
    if (s->vbuf_mask & (1u << i))
      [encoder setVertexBuffer:s->vbuf[i] offset:s->voff[i] atIndex:i];
    if (s->fbuf_mask & (1u << i))
      [encoder setFragmentBuffer:s->fbuf[i] offset:s->foff[i] atIndex:i];
    if (s->fbytes_mask & (1u << i))
      [encoder setFragmentBytes:s->fbytes_ptr[i] length:(NSUInteger)s->fbytes_len[i] atIndex:i];
    if (s->mbuf_mask & (1u << i))
      [encoder setMeshBuffer:s->mbuf[i] offset:s->moff[i] atIndex:i];
    if (s->obuf_mask & (1u << i))
      [encoder setObjectBuffer:s->obuf[i] offset:s->ooff[i] atIndex:i];
    if (s->ftex_mask & (1u << i))
      [encoder setFragmentTexture:s->ftex[i] atIndex:i];
  }
  if (s->pso)
    [encoder setRenderPipelineState:s->pso];
  if (s->has_dss)
    [encoder setDepthStencilState:s->dss];
  if (s->has_stencil_ref)
    [encoder setStencilReferenceValue:s->stencil_ref];
  if (s->has_raster) {
    [encoder setTriangleFillMode:(MTLTriangleFillMode)s->fill_mode];
    [encoder setCullMode:(MTLCullMode)s->cull_mode];
    [encoder setDepthClipMode:(MTLDepthClipMode)s->depth_clip_mode];
    [encoder setDepthBias:s->depth_bias slopeScale:s->slope_scale clamp:s->depth_bias_clamp];
    [encoder setFrontFacingWinding:(MTLWinding)s->winding];
  }
  if (s->has_viewports && s->viewports_ptr)
    [encoder setViewports:s->viewports_ptr count:s->viewport_count];
  if (s->has_single_viewport)
    [encoder setViewport:s->single_viewport];
  if (s->has_scissors && s->scissors_ptr)
    [encoder setScissorRects:s->scissors_ptr count:s->scissor_count];
  if (s->has_single_scissor)
    [encoder setScissorRect:s->single_scissor];
  if (s->has_blend)
    [encoder setBlendColorRed:s->blend_r green:s->blend_g blue:s->blend_b alpha:s->blend_a];
  if (s->has_vis && s->vis_mode == MTLVisibilityResultModeDisabled)
    [encoder setVisibilityResultMode:(MTLVisibilityResultMode)s->vis_mode offset:s->vis_offset];
  else if (s->has_vis && s->vis_mode != MTLVisibilityResultModeDisabled) {
    static int warned_vis_split = 0;
    if (!warned_vis_split && malt_present_trace_enabled()) {
      warned_vis_split = 1;
      fprintf(stderr, "[dxmt-split] skipping duplicate visibilityResultMode replay across SplitPass to preserve offset=%llu\n",
              (unsigned long long)s->vis_offset);
      fflush(stderr);
    }
  }
}

static uint32_t
count_render_splits(const struct wmtcmd_base *next) {
  uint32_t splits = 0;
  while (next) {
    if ((enum WMTRenderCommandType)next->type == WMTRenderCommandSplitPass)
      splits++;
    next = WMT_HOSTPTR(next->next.ptr);
  }
  return splits;
}

static void
encode_render_commands_ex(
    id<MTLCommandBuffer> cmdbuf,
    const struct WMTRenderPassInfo *rinfo,
    id<MTLRenderCommandEncoder> *io_encoder,
    const struct wmtcmd_base *next,
    struct mtl_render_state_shadow *shadow,
    uint32_t remaining_splits
) {
  id<MTLRenderCommandEncoder> encoder = *io_encoder;
  while (next) {
    switch ((enum WMTRenderCommandType)next->type) {
    default:
      assert(!next->type && "unhandled render command type");
      break;
    case WMTRenderCommandNop:
      break;
    case WMTRenderCommandSplitPass: {
      struct wmtcmd_render_split_pass *body = (struct wmtcmd_render_split_pass *)next;
      if (cmdbuf && rinfo && remaining_splits > 0) {
        id<MTLFence> fence = (id<MTLFence>)body->fence;
        if (fence)
          [encoder updateFence:fence afterStages:MTLRenderStageFragment];
        [encoder endEncoding];
        remaining_splits--;
        MTLRenderPassDescriptor *cont_desc = build_render_pass_descriptor(rinfo, 1, remaining_splits > 0 ? 1 : 0);
        encoder = [cmdbuf renderCommandEncoderWithDescriptor:cont_desc];
        [cont_desc release];
        if (fence)
          [encoder waitForFence:fence
                   beforeStages:(MTLRenderStageVertex | MTLRenderStageObject | MTLRenderStageMesh |
                                 MTLRenderStageFragment)];
        if (shadow)
          replay_render_state_shadow(encoder, shadow);
        *io_encoder = encoder;
      } else {
        [encoder memoryBarrierWithScope:(MTLBarrierScopeBuffers | MTLBarrierScopeTextures)
                            afterStages:MTLRenderStageFragment
                           beforeStages:(MTLRenderStageVertex | MTLRenderStageFragment)];
      }
      break;
    }
    case WMTRenderCommandUseResource: {
      struct wmtcmd_render_useresource *body = (struct wmtcmd_render_useresource *)next;
      [encoder useResource:(id<MTLResource>)body->resource
                     usage:(MTLResourceUsage)body->usage
                    stages:(MTLRenderStages)body->stages];
      render_state_shadow_record_use_resource(
          shadow, (id<MTLResource>)body->resource, (MTLResourceUsage)body->usage, (MTLRenderStages)body->stages
      );
      break;
    }
    case WMTRenderCommandSetVertexBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      [encoder setVertexBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
      if (shadow && body->index < 31) {
        shadow->vbuf_mask |= (1u << body->index);
        shadow->vbuf[body->index] = (id<MTLBuffer>)body->buffer;
        shadow->voff[body->index] = body->offset;
      }
      break;
    }
    case WMTRenderCommandSetVertexBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      [encoder setVertexBufferOffset:body->offset atIndex:body->index];
      if (shadow && body->index < 31)
        shadow->voff[body->index] = body->offset;
      break;
    }
    case WMTRenderCommandSetFragmentBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      [encoder setFragmentBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
      if (shadow && body->index < 31) {
        shadow->fbuf_mask |= (1u << body->index);
        shadow->fbytes_mask &= ~(1u << body->index);
        shadow->fbuf[body->index] = (id<MTLBuffer>)body->buffer;
        shadow->foff[body->index] = body->offset;
      }
      break;
    }
    case WMTRenderCommandSetFragmentBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      [encoder setFragmentBufferOffset:body->offset atIndex:body->index];
      if (shadow && body->index < 31)
        shadow->foff[body->index] = body->offset;
      break;
    }
    case WMTRenderCommandSetMeshBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      [encoder setMeshBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
      if (shadow && body->index < 31) {
        shadow->mbuf_mask |= (1u << body->index);
        shadow->mbuf[body->index] = (id<MTLBuffer>)body->buffer;
        shadow->moff[body->index] = body->offset;
      }
      break;
    }
    case WMTRenderCommandSetMeshBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      [encoder setMeshBufferOffset:body->offset atIndex:body->index];
      if (shadow && body->index < 31)
        shadow->moff[body->index] = body->offset;
      break;
    }
    case WMTRenderCommandSetObjectBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      [encoder setObjectBuffer:(id<MTLBuffer>)body->buffer offset:body->offset atIndex:body->index];
      if (shadow && body->index < 31) {
        shadow->obuf_mask |= (1u << body->index);
        shadow->obuf[body->index] = (id<MTLBuffer>)body->buffer;
        shadow->ooff[body->index] = body->offset;
      }
      break;
    }
    case WMTRenderCommandSetObjectBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      [encoder setObjectBufferOffset:body->offset atIndex:body->index];
      if (shadow && body->index < 31)
        shadow->ooff[body->index] = body->offset;
      break;
    }
    case WMTRenderCommandSetFragmentBytes: {
      struct wmtcmd_render_setbytes *body = (struct wmtcmd_render_setbytes *)next;
      const void *ptr = WMT_HOSTPTR(body->bytes.ptr);
      [encoder setFragmentBytes:ptr length:body->length atIndex:body->index];
      if (shadow && body->index < 31) {
        shadow->fbytes_mask |= (1u << body->index);
        shadow->fbuf_mask &= ~(1u << body->index);
        shadow->fbytes_ptr[body->index] = ptr;
        shadow->fbytes_len[body->index] = body->length;
      }
      break;
    }
    case WMTRenderCommandSetFragmentTexture: {
      struct wmtcmd_render_settexture *body = (struct wmtcmd_render_settexture *)next;
      [encoder setFragmentTexture:(id<MTLTexture>)body->texture atIndex:body->index];
      if (shadow && body->index < 31) {
        shadow->ftex_mask |= (1u << body->index);
        shadow->ftex[body->index] = (id<MTLTexture>)body->texture;
      }
      break;
    }
    case WMTRenderCommandSetRasterizerState: {
      struct wmtcmd_render_setrasterizerstate *body = (struct wmtcmd_render_setrasterizerstate *)next;
      [encoder setTriangleFillMode:(MTLTriangleFillMode)body->fill_mode];
      [encoder setCullMode:(MTLCullMode)body->cull_mode];
      [encoder setDepthClipMode:(MTLDepthClipMode)body->depth_clip_mode];
      [encoder setDepthBias:body->depth_bias slopeScale:body->scole_scale clamp:body->depth_bias_clamp];
      [encoder setFrontFacingWinding:(MTLWinding)body->winding];
      if (shadow) {
        shadow->has_raster = 1;
        shadow->fill_mode = (uint8_t)body->fill_mode;
        shadow->cull_mode = (uint8_t)body->cull_mode;
        shadow->depth_clip_mode = (uint8_t)body->depth_clip_mode;
        shadow->depth_bias = body->depth_bias;
        shadow->slope_scale = body->scole_scale;
        shadow->depth_bias_clamp = body->depth_bias_clamp;
        shadow->winding = (uint8_t)body->winding;
      }
      break;
    }
    case WMTRenderCommandSetViewports: {
      struct wmtcmd_render_setviewports *body = (struct wmtcmd_render_setviewports *)next;
      const MTLViewport *vps = (const MTLViewport *)WMT_HOSTPTR(body->viewports.ptr);
      [encoder setViewports:vps count:body->viewport_count];
      if (shadow) {
        shadow->has_viewports = 1;
        shadow->has_single_viewport = 0;
        shadow->viewports_ptr = vps;
        shadow->viewport_count = body->viewport_count;
      }
      break;
    }
    case WMTRenderCommandSetScissorRects: {
      struct wmtcmd_render_setscissorrects *body = (struct wmtcmd_render_setscissorrects *)next;
      const MTLScissorRect *srs = (const MTLScissorRect *)WMT_HOSTPTR(body->scissor_rects.ptr);
      [encoder setScissorRects:srs count:body->rect_count];
      if (shadow) {
        shadow->has_scissors = 1;
        shadow->has_single_scissor = 0;
        shadow->scissors_ptr = srs;
        shadow->scissor_count = body->rect_count;
      }
      break;
    }
    case WMTRenderCommandSetPSO: {
      struct wmtcmd_render_setpso *body = (struct wmtcmd_render_setpso *)next;
      [encoder setRenderPipelineState:(id<MTLRenderPipelineState>)body->pso];
      if (shadow)
        shadow->pso = (id<MTLRenderPipelineState>)body->pso;
      break;
    }
    case WMTRenderCommandSetDSSO: {
      struct wmtcmd_render_setdsso *body = (struct wmtcmd_render_setdsso *)next;
      [encoder setDepthStencilState:(id<MTLDepthStencilState>)body->dsso];
      [encoder setStencilReferenceValue:body->stencil_ref];
      if (shadow) {
        shadow->has_dss = 1;
        shadow->dss = (id<MTLDepthStencilState>)body->dsso;
        shadow->has_stencil_ref = 1;
        shadow->stencil_ref = body->stencil_ref;
      }
      break;
    }
    case WMTRenderCommandSetDepthStencilState: {
      struct wmtcmd_render_setdepthstencilstate *body = (struct wmtcmd_render_setdepthstencilstate *)next;
      [encoder setDepthStencilState:(id<MTLDepthStencilState>)body->depth_stencil_state];
      if (shadow) {
        shadow->has_dss = 1;
        shadow->dss = (id<MTLDepthStencilState>)body->depth_stencil_state;
      }
      break;
    }
    case WMTRenderCommandSetBlendFactorAndStencilRef: {
      struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)next;
      [encoder setBlendColorRed:body->red green:body->green blue:body->blue alpha:body->alpha];
      [encoder setStencilReferenceValue:body->stencil_ref];
      if (shadow) {
        shadow->has_blend = 1;
        shadow->blend_r = body->red;
        shadow->blend_g = body->green;
        shadow->blend_b = body->blue;
        shadow->blend_a = body->alpha;
        shadow->has_stencil_ref = 1;
        shadow->stencil_ref = body->stencil_ref;
      }
      break;
    }
    case WMTRenderCommandSetBlendFactor: {
      struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)next;
      [encoder setBlendColorRed:body->red green:body->green blue:body->blue alpha:body->alpha];
      if (shadow) {
        shadow->has_blend = 1;
        shadow->blend_r = body->red;
        shadow->blend_g = body->green;
        shadow->blend_b = body->blue;
        shadow->blend_a = body->alpha;
      }
      break;
    }
    case WMTRenderCommandSetStencilRef: {
      struct wmtcmd_render_setstencilref *body = (struct wmtcmd_render_setstencilref *)next;
      [encoder setStencilReferenceValue:body->stencil_ref];
      if (shadow) {
        shadow->has_stencil_ref = 1;
        shadow->stencil_ref = body->stencil_ref;
      }
      break;
    }
    case WMTRenderCommandSetVisibilityMode: {
      struct wmtcmd_render_setvisibilitymode *body = (struct wmtcmd_render_setvisibilitymode *)next;
      [encoder setVisibilityResultMode:(MTLVisibilityResultMode)body->mode offset:body->offset];
      if (shadow) {
        shadow->has_vis = 1;
        shadow->vis_mode = body->mode;
        shadow->vis_offset = body->offset;
      }
      break;
    }
    case WMTRenderCommandDraw: {
      struct wmtcmd_render_draw *body = (struct wmtcmd_render_draw *)next;
      [encoder drawPrimitives:(MTLPrimitiveType)body->primitive_type
                  vertexStart:body->vertex_start
                  vertexCount:body->vertex_count
                instanceCount:body->instance_count
                 baseInstance:body->base_instance];
      break;
    }
    case WMTRenderCommandDrawIndexed: {
      struct wmtcmd_render_draw_indexed *body = (struct wmtcmd_render_draw_indexed *)next;
      [encoder drawIndexedPrimitives:(MTLPrimitiveType)body->primitive_type
                          indexCount:body->index_count
                           indexType:(MTLIndexType)body->index_type
                         indexBuffer:(id<MTLBuffer>)body->index_buffer
                   indexBufferOffset:body->index_buffer_offset
                       instanceCount:body->instance_count
                          baseVertex:body->base_vertex
                        baseInstance:body->base_instance];
      break;
    }
    case WMTRenderCommandDrawIndirect: {
      struct wmtcmd_render_draw_indirect *body = (struct wmtcmd_render_draw_indirect *)next;
      [encoder drawPrimitives:(MTLPrimitiveType)body->primitive_type
                indirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
          indirectBufferOffset:body->indirect_args_offset];
      break;
    }
    case WMTRenderCommandDrawIndexedIndirect: {
      struct wmtcmd_render_draw_indexed_indirect *body = (struct wmtcmd_render_draw_indexed_indirect *)next;
      [encoder drawIndexedPrimitives:(MTLPrimitiveType)body->primitive_type
                           indexType:(MTLIndexType)body->index_type
                         indexBuffer:(id<MTLBuffer>)body->index_buffer
                   indexBufferOffset:body->index_buffer_offset
                      indirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                indirectBufferOffset:body->indirect_args_offset];
      break;
    }
    case WMTRenderCommandDrawMeshThreadgroups: {
      struct wmtcmd_render_draw_meshthreadgroups *body = (struct wmtcmd_render_draw_meshthreadgroups *)next;
      [encoder drawMeshThreadgroups:MTLSizeMake(
                                        body->threadgroup_per_grid.width, body->threadgroup_per_grid.height,
                                        body->threadgroup_per_grid.depth
                                    )
          threadsPerObjectThreadgroup:MTLSizeMake(
                                          body->object_threadgroup_size.width, body->object_threadgroup_size.height,
                                          body->object_threadgroup_size.depth
                                      )
            threadsPerMeshThreadgroup:MTLSizeMake(
                                          body->mesh_threadgroup_size.width, body->mesh_threadgroup_size.height,
                                          body->mesh_threadgroup_size.depth
                                      )];
      break;
    }
    case WMTRenderCommandDrawMeshThreadgroupsIndirect: {
      struct wmtcmd_render_draw_meshthreadgroups_indirect *body =
          (struct wmtcmd_render_draw_meshthreadgroups_indirect *)next;
      [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                                 indirectBufferOffset:body->indirect_args_offset
                          threadsPerObjectThreadgroup:MTLSizeMake(
                                                          body->object_threadgroup_size.width,
                                                          body->object_threadgroup_size.height,
                                                          body->object_threadgroup_size.depth
                                                      )
                            threadsPerMeshThreadgroup:MTLSizeMake(
                                                          body->mesh_threadgroup_size.width,
                                                          body->mesh_threadgroup_size.height,
                                                          body->mesh_threadgroup_size.depth
                                                      )];
      break;
    }
    case WMTRenderCommandMemoryBarrier: {
      struct wmtcmd_render_memory_barrier *body = (struct wmtcmd_render_memory_barrier *)next;
      [encoder memoryBarrierWithScope:(MTLBarrierScope)body->scope
                          afterStages:(MTLRenderStages)body->stages_after
                         beforeStages:(MTLRenderStages)body->stages_before];
      break;
    }
    case WMTRenderCommandDXMTGeometryDraw: {
      struct wmtcmd_render_dxmt_geometry_draw *body = (struct wmtcmd_render_dxmt_geometry_draw *)next;
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      [encoder drawMeshThreadgroups:MTLSizeMake(body->warp_count, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      break;
    }
    case WMTRenderCommandDXMTGeometryDrawIndexed: {
      struct wmtcmd_render_dxmt_geometry_draw_indexed *body = (struct wmtcmd_render_dxmt_geometry_draw_indexed *)next;
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      [encoder drawMeshThreadgroups:MTLSizeMake(body->warp_count, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      break;
    }
    case WMTRenderCommandDXMTGeometryDrawIndirect: {
      struct wmtcmd_render_dxmt_geometry_draw_indirect *body = (struct wmtcmd_render_dxmt_geometry_draw_indirect *)next;
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
      [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                                 indirectBufferOffset:body->dispatch_args_offset
                          threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
                            threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      break;
    }
    case WMTRenderCommandDXMTGeometryDrawIndexedIndirect: {
      struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect *body =
          (struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect *)next;
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
      [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                                 indirectBufferOffset:body->dispatch_args_offset
                          threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
                            threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      break;
    }
    case WMTRenderCommandDXMTTessellationMeshDraw: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw *)next;
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      [encoder drawMeshThreadgroups:MTLSizeMake(body->patch_per_mesh_instance, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      break;
    }
    case WMTRenderCommandDXMTTessellationMeshDrawIndexed: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed *body =
          (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed *)next;
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
      [encoder setObjectBufferOffset:body->draw_arguments_offset atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      [encoder drawMeshThreadgroups:MTLSizeMake(body->patch_per_mesh_instance, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      break;
    }

    case WMTRenderCommandDXMTTessellationMeshDrawIndirect: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect *)next;
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
      [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                                 indirectBufferOffset:body->dispatch_args_offset
                          threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
                            threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      break;
    }
    case WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect *body =
          (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect *)next;
      [encoder setObjectBuffer:(id<MTLBuffer>)body->index_buffer
                        offset:body->index_buffer_offset
                       atIndex:SM50_BINDING_INDEX_INDEX_BUFFER];
      [encoder setObjectBuffer:(id<MTLBuffer>)body->indirect_args_buffer
                        offset:body->indirect_args_offset
                       atIndex:SM50_BINDING_INDEX_INDIRECT_ARGUMENTS];
      [encoder drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)body->dispatch_args_buffer
                                 indirectBufferOffset:body->dispatch_args_offset
                          threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
                            threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      [encoder setObjectBuffer:(id<MTLBuffer>)body->imm_draw_arguments
                        offset:0
                       atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      break;
    }
    case WMTRenderCommandUpdateFence: {
      struct wmtcmd_render_fence_op *body = (struct wmtcmd_render_fence_op *)next;
      [encoder updateFence:(id<MTLFence>)body->fence afterStages:(MTLRenderStages)body->stages];
      break;
    }
    case WMTRenderCommandWaitForFence: {
      struct wmtcmd_render_fence_op *body = (struct wmtcmd_render_fence_op *)next;
      [encoder waitForFence:(id<MTLFence>)body->fence beforeStages:(MTLRenderStages)body->stages];
      break;
    }
    case WMTRenderCommandSetViewport: {
      struct wmtcmd_render_setviewport *body = (struct wmtcmd_render_setviewport *)next;
      union {
        struct WMTViewport src;
        MTLViewport dst;
      } u = {.src = body->viewport};
      [encoder setViewport:u.dst];
      if (shadow) {
        shadow->has_single_viewport = 1;
        shadow->has_viewports = 0;
        shadow->single_viewport = u.dst;
      }
      break;
    }
    case WMTRenderCommandSetScissorRect: {
      struct wmtcmd_render_setscissorrect *body = (struct wmtcmd_render_setscissorrect *)next;
      union {
        struct WMTScissorRect src;
        MTLScissorRect dst;
      } u = {.src = body->scissor_rect};
      [encoder setScissorRect:u.dst];
      if (shadow) {
        shadow->has_single_scissor = 1;
        shadow->has_scissors = 0;
        shadow->single_scissor = u.dst;
      }
      break;
    }
    case WMTRenderCommandDispatchThreadsPerTile: {
      struct wmtcmd_render_dispatch_threads_per_tile *body = (struct wmtcmd_render_dispatch_threads_per_tile *)next;
      [encoder dispatchThreadsPerTile:MTLSizeMake(body->width, body->height, 1)];
      break;
    }
    case WMTRenderCommandExecuteCommandsInBuffer: {
      struct wmtcmd_render_executecommands *body = (struct wmtcmd_render_executecommands *)next;
      [encoder executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                             withRange:NSMakeRange(body->location, body->length)];
      break;
    }
    }
    next = WMT_HOSTPTR(next->next.ptr);
  }
}

static NTSTATUS
_MTLRenderCommandEncoder_encodeCommands(void *obj) {
  struct unixcall_generic_obj_cmd_noret *params = obj;
  id<MTLRenderCommandEncoder> encoder = (id<MTLRenderCommandEncoder>)params->encoder;
  encode_render_commands_ex(nil, NULL, &encoder, WMT_HOSTPTR(params->cmd_head.ptr), NULL, 0);
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeBatch(void *obj) {
  struct unixcall_cmdbuf_encode_batch *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->cmdbuf;
  const struct WMTBatchPassDesc *passes = WMT_HOSTPTR(params->passes.ptr);
  uint32_t count = params->pass_count;
  if (!cmdbuf || !passes || count == 0)
    return STATUS_SUCCESS;

  @autoreleasepool {
    for (uint32_t i = 0; i < count; i++) {
      const struct WMTBatchPassDesc *p = &passes[i];
      const obj_handle_t *w_pre = WMT_HOSTPTR(p->wait_fences_pre.ptr);
      const obj_handle_t *w_frag = WMT_HOSTPTR(p->wait_fences_frag.ptr);
      const obj_handle_t *u_pre = WMT_HOSTPTR(p->update_fences_pre.ptr);
      const obj_handle_t *u_frag = WMT_HOSTPTR(p->update_fences_frag.ptr);
      const struct wmtcmd_base *cmd_head = WMT_HOSTPTR(p->cmd_head.ptr);
      const char *label = WMT_HOSTPTR(p->label.ptr);

      switch ((enum WMTBatchPassType)p->type) {
      case WMTBatchPassRender: {
        const struct WMTRenderPassInfo *rinfo = WMT_HOSTPTR(p->render_pass_info.ptr);
        if (!rinfo)
          break;
        uint32_t splits = count_render_splits(cmd_head);
        MTLRenderPassDescriptor *desc = build_render_pass_descriptor(rinfo, 0, splits > 0 ? 1 : 0);
        id<MTLRenderCommandEncoder> encoder = [cmdbuf renderCommandEncoderWithDescriptor:desc];
        [desc release];
        if (label)
          encoder.label = [NSString stringWithUTF8String:label];
        for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
          [encoder waitForFence:(id<MTLFence>)w_pre[f]
                   beforeStages:(MTLRenderStageVertex | MTLRenderStageObject | MTLRenderStageMesh)];
        for (uint32_t f = 0; f < p->wait_fences_frag_count; f++)
          [encoder waitForFence:(id<MTLFence>)w_frag[f] beforeStages:MTLRenderStageFragment];

        struct mtl_render_state_shadow shadow;
        memset(&shadow, 0, sizeof(shadow));
        shadow.track_use_resources = (splits > 0) ? 1 : 0;
        id<MTLBuffer> argbuf = (id<MTLBuffer>)p->argbuf;
        if (argbuf) {
          [encoder setVertexBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_VERTEX_BUFFER];
          [encoder setVertexBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
          [encoder setVertexBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
          shadow.vbuf_mask |= (1u << SM50_BINDING_INDEX_VERTEX_BUFFER) |
                              (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                              (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
          shadow.vbuf[SM50_BINDING_INDEX_VERTEX_BUFFER] = argbuf;
          shadow.vbuf[SM50_BINDING_INDEX_CONSTANT_BUFFER] = argbuf;
          shadow.vbuf[SM50_BINDING_INDEX_ARGUMENT_TABLE] = argbuf;
          if (p->flags & WMTBatchFlagHasSO) {
            [encoder setVertexBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_STREAM_OUTPUT0];
            shadow.vbuf_mask |= (1u << SM50_BINDING_INDEX_STREAM_OUTPUT0);
            shadow.vbuf[SM50_BINDING_INDEX_STREAM_OUTPUT0] = argbuf;
          }
          [encoder setFragmentBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
          [encoder setFragmentBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
          shadow.fbuf_mask |= (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                              (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
          shadow.fbuf[SM50_BINDING_INDEX_CONSTANT_BUFFER] = argbuf;
          shadow.fbuf[SM50_BINDING_INDEX_ARGUMENT_TABLE] = argbuf;
          if (p->flags & (WMTBatchFlagHasGeom | WMTBatchFlagHasTess)) {
            [encoder setObjectBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_VERTEX_BUFFER];
            [encoder setObjectBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
            [encoder setObjectBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
            [encoder setObjectBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
            shadow.obuf_mask |= (1u << SM50_BINDING_INDEX_VERTEX_BUFFER) |
                                (1u << SM50_BINDING_INDEX_DRAW_ARGUMENTS) |
                                (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                                (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
            shadow.obuf[SM50_BINDING_INDEX_VERTEX_BUFFER] = argbuf;
            shadow.obuf[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = argbuf;
            shadow.obuf[SM50_BINDING_INDEX_CONSTANT_BUFFER] = argbuf;
            shadow.obuf[SM50_BINDING_INDEX_ARGUMENT_TABLE] = argbuf;
            if (p->flags & WMTBatchFlagHasTess) {
              [encoder setObjectBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER2];
              [encoder setObjectBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE2];
              shadow.obuf_mask |= (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER2) |
                                  (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE2);
              shadow.obuf[SM50_BINDING_INDEX_CONSTANT_BUFFER2] = argbuf;
              shadow.obuf[SM50_BINDING_INDEX_ARGUMENT_TABLE2] = argbuf;
            }
            [encoder setMeshBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
            [encoder setMeshBuffer:argbuf offset:0 atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
            shadow.mbuf_mask |= (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                                (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
            shadow.mbuf[SM50_BINDING_INDEX_CONSTANT_BUFFER] = argbuf;
            shadow.mbuf[SM50_BINDING_INDEX_ARGUMENT_TABLE] = argbuf;
          }
        }
        if (cmd_head)
          encode_render_commands_ex(cmdbuf, rinfo, &encoder, cmd_head, &shadow, splits);
        render_state_shadow_free(&shadow);
        for (uint32_t f = 0; f < p->update_fences_frag_count; f++)
          [encoder updateFence:(id<MTLFence>)u_frag[f] afterStages:MTLRenderStageFragment];
        for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
          [encoder updateFence:(id<MTLFence>)u_pre[f]
                   afterStages:(MTLRenderStageVertex | MTLRenderStageObject | MTLRenderStageMesh)];
        [encoder endEncoding];
        break;
      }
      case WMTBatchPassCompute: {
        MTLDispatchType dtype =
            (p->flags & WMTBatchFlagComputeConcurrent) ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
        id<MTLComputeCommandEncoder> encoder = [cmdbuf computeCommandEncoderWithDispatchType:dtype];
        for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
          [encoder waitForFence:(id<MTLFence>)w_pre[f]];
        if (p->argbuf) {
          [encoder setBuffer:(id<MTLBuffer>)p->argbuf offset:0 atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
          [encoder setBuffer:(id<MTLBuffer>)p->argbuf offset:0 atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
        }
        if (cmd_head)
          encode_compute_commands(encoder, cmd_head);
        for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
          [encoder updateFence:(id<MTLFence>)u_pre[f]];
        [encoder endEncoding];
        break;
      }
      case WMTBatchPassBlit: {
        id<MTLBlitCommandEncoder> encoder = [cmdbuf blitCommandEncoder];
        for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
          [encoder waitForFence:(id<MTLFence>)w_pre[f]];
        if (cmd_head)
          encode_blit_commands(encoder, cmd_head);
        for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
          [encoder updateFence:(id<MTLFence>)u_pre[f]];
        [encoder endEncoding];
        break;
      }
      case WMTBatchPassSignalEvent:
        [cmdbuf encodeSignalEvent:(id<MTLEvent>)p->event value:p->event_value];
        break;
      case WMTBatchPassWaitEvent:
        [cmdbuf encodeWaitForEvent:(id<MTLEvent>)p->event value:p->event_value];
        break;
      case WMTBatchPassTimestamp:
        break;
      case WMTBatchPassSpatialScale:
        break;
      }
    }
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_pixelFormat(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle pixelFormat];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_width(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle width];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_height(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle height];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_depth(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle depth];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_arrayLength(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle arrayLength];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_mipmapLevelCount(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLTexture>)params->handle mipmapLevelCount];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_replaceRegion(void *obj) {
  struct unixcall_mtltexture_replaceregion *params = obj;
  [(id<MTLTexture>)params->texture replaceRegion:MTLRegionMake3D(
                                                     params->origin.x, params->origin.y, params->origin.z,
                                                     params->size.width, params->size.height, params->size.depth
                                                 )
                                     mipmapLevel:params->level
                                           slice:params->slice
                                       withBytes:WMT_HOSTPTR(params->data.ptr)
                                     bytesPerRow:params->bytes_per_row
                                   bytesPerImage:params->bytes_per_image];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBuffer_didModifyRange(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  [(id<MTLBuffer>)params->handle didModifyRange:NSMakeRange(params->arg, params->ret)];
  return STATUS_SUCCESS;
}

static bool
malt_present_trace_enabled(void) {
  static int state = -1;
  if (state < 0) {
    const char *env = getenv("DXMT_PRESENT_TRACE");
    state = (env && env[0] && env[0] != '0') ? 1 : 0;
  }
  return state == 1;
}

#define MALT_MAX_TELEMETRY_LAYERS 16

typedef struct {
  uintptr_t layer_key;
  uint64_t presented_count;
  uint64_t dropped_count;
  double last_presented_time_s;
  uint64_t last_interval_ns;
  uint64_t ewma_interval_ns;
  uint64_t last_latency_ns;
  uint32_t screen_max_fps;
  uint32_t flags;
} malt_layer_telemetry_t;

static pthread_mutex_t malt_scanout_lock = PTHREAD_MUTEX_INITIALIZER;
static malt_layer_telemetry_t malt_layer_telemetry[MALT_MAX_TELEMETRY_LAYERS];
static uint32_t malt_layer_telemetry_rr = 0;
static double malt_scanout_window_start = 0.0;
static double malt_scanout_last_time = 0.0;
static uint64_t malt_scanout_presented = 0;
static uint64_t malt_scanout_dropped = 0;
static double malt_scanout_lat_sum = 0.0;
static double malt_scanout_lat_min = 1e9;
static double malt_scanout_lat_max = 0.0;
static double malt_scanout_intervals[256];
static uint32_t malt_scanout_interval_count = 0;
static uint32_t malt_scanout_lt8 = 0;
static uint32_t malt_scanout_n83 = 0;
static uint32_t malt_scanout_n16 = 0;

static malt_layer_telemetry_t *
malt_find_or_alloc_telemetry_locked(uintptr_t layer_key, bool create) {
  if (!layer_key)
    return NULL;
  int free_idx = -1;
  for (int i = 0; i < MALT_MAX_TELEMETRY_LAYERS; i++) {
    if (malt_layer_telemetry[i].layer_key == layer_key)
      return &malt_layer_telemetry[i];
    if (free_idx < 0 && malt_layer_telemetry[i].layer_key == 0)
      free_idx = i;
  }
  if (!create)
    return NULL;
  int idx = free_idx >= 0 ? free_idx : (int)(malt_layer_telemetry_rr++ % MALT_MAX_TELEMETRY_LAYERS);
  memset(&malt_layer_telemetry[idx], 0, sizeof(malt_layer_telemetry[idx]));
  malt_layer_telemetry[idx].layer_key = layer_key;
  return &malt_layer_telemetry[idx];
}

static bool
malt_layer_has_hud_active(CAMetalLayer *layer) {
  static int env_on = -1;
  if (env_on < 0) {
    const char *env = getenv("MTL_HUD_ENABLED");
    env_on = (env && env[0] && env[0] != '0') ? 1 : 0;
  }
  if (!layer)
    return env_on == 1;
  if (@available(macOS 13.0, *)) {
    NSDictionary *props = layer.developerHUDProperties;
    if (props) {
      id mode = props[@"mode"];
      if ([mode isKindOfClass:[NSString class]]) {
        if ([(NSString *)mode isEqualToString:@"off"])
          return false;
        return true;
      }
    }
  }
  return env_on == 1;
}

static int
malt_cmp_double(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da > db) - (da < db);
}

static void
malt_attach_scanout_probe(id<MTLDrawable> drawable) {
  if (!drawable)
    return;
  uintptr_t layer_key = 0;
  if ([drawable respondsToSelector:@selector(layer)]) {
    CAMetalLayer *layer = [(id<CAMetalDrawable>)drawable layer];
    layer_key = (uintptr_t)layer;
  }
  double submit_t = CACurrentMediaTime();
  bool trace_on = malt_present_trace_enabled();
  [drawable addPresentedHandler:^(id<MTLDrawable> d) {
    double pt = d.presentedTime;
    double now = CACurrentMediaTime();
    pthread_mutex_lock(&malt_scanout_lock);
    malt_layer_telemetry_t *lt = malt_find_or_alloc_telemetry_locked(layer_key, true);
    if (lt) {
      if (pt <= 0.0) {
        lt->dropped_count++;
      } else {
        lt->presented_count++;
        double lat_s = pt - submit_t;
        if (lat_s >= 0.0 && lat_s < 5.0)
          lt->last_latency_ns = (uint64_t)(lat_s * 1e9);
        if (lt->last_presented_time_s > 0.0 && pt > lt->last_presented_time_s) {
          uint64_t iv_ns = (uint64_t)((pt - lt->last_presented_time_s) * 1e9);
          lt->last_interval_ns = iv_ns;
          if (lt->ewma_interval_ns == 0)
            lt->ewma_interval_ns = iv_ns;
          else
            lt->ewma_interval_ns = (lt->ewma_interval_ns * 7 + iv_ns) / 8;
        }
        lt->last_presented_time_s = pt;
      }
    }
    if (trace_on) {
      if (malt_scanout_window_start <= 0.0)
        malt_scanout_window_start = now;
      if (pt <= 0.0) {
        malt_scanout_dropped++;
      } else {
        malt_scanout_presented++;
        double lat_ms = (pt - submit_t) * 1000.0;
        if (lat_ms >= 0.0 && lat_ms < 5000.0) {
          malt_scanout_lat_sum += lat_ms;
          if (lat_ms < malt_scanout_lat_min) malt_scanout_lat_min = lat_ms;
          if (lat_ms > malt_scanout_lat_max) malt_scanout_lat_max = lat_ms;
        }
        if (malt_scanout_last_time > 0.0 && pt > malt_scanout_last_time) {
          double iv_ms = (pt - malt_scanout_last_time) * 1000.0;
          if (malt_scanout_interval_count < 256)
            malt_scanout_intervals[malt_scanout_interval_count++] = iv_ms;
          if (iv_ms < 8.0) malt_scanout_lt8++;
          else if (iv_ms <= 8.7) malt_scanout_n83++;
          else if (iv_ms >= 16.0 && iv_ms <= 17.3) malt_scanout_n16++;
        }
        malt_scanout_last_time = pt;
      }
      double elapsed = now - malt_scanout_window_start;
      if (elapsed >= 0.5 && (malt_scanout_presented + malt_scanout_dropped) >= 10) {
        double fps = malt_scanout_presented / elapsed;
        double avg_lat = malt_scanout_presented ? (malt_scanout_lat_sum / malt_scanout_presented) : 0.0;
        double p50 = 0.0, iv_min = 0.0, iv_max = 0.0;
        if (malt_scanout_interval_count > 0) {
          qsort(malt_scanout_intervals, malt_scanout_interval_count, sizeof(double), malt_cmp_double);
          iv_min = malt_scanout_intervals[0];
          p50 = malt_scanout_intervals[malt_scanout_interval_count / 2];
          iv_max = malt_scanout_intervals[malt_scanout_interval_count - 1];
        }
        fprintf(stderr,
                "[dxmt-scanout] scanoutFPS=%.1f pres=%llu drop=%llu avgLat=%.2fms minLat=%.2fms maxLat=%.2fms intMin=%.2fms intP50=%.2fms intMax=%.2fms lt8=%u n83=%u n16=%u\n",
                fps, (unsigned long long)malt_scanout_presented, (unsigned long long)malt_scanout_dropped,
                avg_lat, malt_scanout_lat_min < 1e8 ? malt_scanout_lat_min : 0.0, malt_scanout_lat_max,
                iv_min, p50, iv_max, malt_scanout_lt8, malt_scanout_n83, malt_scanout_n16);
        fflush(stderr);
        malt_scanout_window_start = now;
        malt_scanout_presented = 0;
        malt_scanout_dropped = 0;
        malt_scanout_lat_sum = 0.0;
        malt_scanout_lat_min = 1e9;
        malt_scanout_lat_max = 0.0;
        malt_scanout_interval_count = 0;
        malt_scanout_lt8 = 0;
        malt_scanout_n83 = 0;
        malt_scanout_n16 = 0;
      }
    }
    pthread_mutex_unlock(&malt_scanout_lock);
  }];
}

static NTSTATUS
_MetalLayer_getPresentStats(void *obj) {
  struct unixcall_generic_obj_ptr_noret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  struct WMTLayerPresentStats *out = WMT_HOSTPTR(params->arg.ptr);
  memset(out, 0, sizeof(*out));
  double now_s = CACurrentMediaTime();
  out->last_host_time_ns = now_s > 0.0 ? (uint64_t)(now_s * 1e9) : 0;
  pthread_mutex_lock(&malt_scanout_lock);
  malt_layer_telemetry_t *lt = malt_find_or_alloc_telemetry_locked((uintptr_t)layer, false);
  if (lt) {
    out->presented_count = lt->presented_count;
    out->dropped_count = lt->dropped_count;
    out->last_presented_time_ns = lt->last_presented_time_s > 0.0 ? (uint64_t)(lt->last_presented_time_s * 1e9) : 0;
    out->last_interval_ns = lt->last_interval_ns;
    out->ewma_interval_ns = lt->ewma_interval_ns;
    out->last_latency_ns = lt->last_latency_ns;
    out->screen_max_fps = lt->screen_max_fps;
    out->flags = lt->flags;
  }
  pthread_mutex_unlock(&malt_scanout_lock);
  return STATUS_SUCCESS;
}

#define MALT_COMPLETION_RING_CAP 128

typedef struct {
  _Atomic int refcount;
  pthread_mutex_t lock;
  pthread_cond_t cond;
  bool stopped;
  bool overflowed;
  uint32_t head;
  uint32_t tail;
  uint32_t count;
  struct WMTCompletionRecord ring[MALT_COMPLETION_RING_CAP];
} malt_completion_monitor_t;

static void
malt_completion_monitor_retain(malt_completion_monitor_t *mon) {
  atomic_fetch_add_explicit(&mon->refcount, 1, memory_order_relaxed);
}

static void
malt_completion_monitor_release(malt_completion_monitor_t *mon) {
  if (atomic_fetch_sub_explicit(&mon->refcount, 1, memory_order_acq_rel) == 1) {
    pthread_cond_destroy(&mon->cond);
    pthread_mutex_destroy(&mon->lock);
    free(mon);
  }
}

static NTSTATUS
_WMTCompletionMonitor_create(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  malt_completion_monitor_t *mon = calloc(1, sizeof(*mon));
  if (mon) {
    atomic_init(&mon->refcount, 1);
    pthread_mutex_init(&mon->lock, NULL);
    pthread_cond_init(&mon->cond, NULL);
  }
  params->ret = (obj_handle_t)mon;
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTCompletionMonitor_destroy(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  malt_completion_monitor_t *mon = (malt_completion_monitor_t *)params->handle;
  if (!mon)
    return STATUS_SUCCESS;
  pthread_mutex_lock(&mon->lock);
  mon->stopped = true;
  pthread_cond_broadcast(&mon->cond);
  pthread_mutex_unlock(&mon->lock);
  malt_completion_monitor_release(mon);
  return STATUS_SUCCESS;
}

static void
malt_completion_monitor_push(malt_completion_monitor_t *mon, uint64_t seq, double gs, double ge, uint32_t status) {
  struct WMTCompletionRecord rec;
  rec.seq = seq;
  rec.gpu_start_ns = gs > 0.0 ? (uint64_t)(gs * 1e9) : 0;
  rec.gpu_end_ns = ge > 0.0 ? (uint64_t)(ge * 1e9) : 0;
  rec.status = status;
  rec.reserved = 0;

  pthread_mutex_lock(&mon->lock);
  if (!mon->stopped) {
    if (mon->count < MALT_COMPLETION_RING_CAP) {
      mon->ring[mon->tail] = rec;
      mon->tail = (mon->tail + 1) % MALT_COMPLETION_RING_CAP;
      mon->count++;
    } else {
      /* Overwrite oldest only if ring overflows and flag overflow so waiter can fall back to status polling. */
      mon->ring[mon->tail] = rec;
      mon->tail = (mon->tail + 1) % MALT_COMPLETION_RING_CAP;
      mon->head = (mon->head + 1) % MALT_COMPLETION_RING_CAP;
      mon->overflowed = true;
    }
    pthread_cond_broadcast(&mon->cond);
  }
  pthread_mutex_unlock(&mon->lock);
}

static NTSTATUS
_MTLCommandBuffer_addCompletionMonitor(void *obj) {
  struct unixcall_generic_obj_obj_uint64_noret *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->handle;
  malt_completion_monitor_t *mon = (malt_completion_monitor_t *)params->arg0;
  uint64_t seq = params->arg1;
  if (!cmdbuf || !mon)
    return STATUS_SUCCESS;
  malt_completion_monitor_retain(mon);
  [cmdbuf addCompletedHandler:^(id<MTLCommandBuffer> cb) {
    malt_completion_monitor_push(mon, seq, cb.GPUStartTime, cb.GPUEndTime, (uint32_t)cb.status);
    malt_completion_monitor_release(mon);
  }];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_create(void *obj) {
  struct unixcall_residencyset_create *params = obj;
  params->ret = 0;
  if (@available(macOS 15.0, *)) {
    id<MTLDevice> device = (id<MTLDevice>)params->device;
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)params->queue;
    if (!device || !queue)
      return STATUS_SUCCESS;
    MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
    desc.label = @"MaltDXMTResidencySet";
    if (params->initial_capacity > 0)
      desc.initialCapacity = params->initial_capacity;
    NSError *err = nil;
    id<MTLResidencySet> resSet = [device newResidencySetWithDescriptor:desc error:&err];
    [desc release];
    if (!resSet || err) {
      if (err)
        fprintf(stderr, "[dxmt-residency] create failed: %s\n", [[err localizedDescription] UTF8String]);
      if (resSet)
        [resSet release];
      return STATUS_SUCCESS;
    }
    [resSet requestResidency];
    [queue addResidencySet:resSet];
    params->ret = (obj_handle_t)resSet;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_destroy(void *obj) {
  struct unixcall_generic_obj_obj_noret *params = obj;
  if (@available(macOS 15.0, *)) {
    id<MTLResidencySet> resSet = (id<MTLResidencySet>)params->handle;
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>)params->arg;
    if (queue && resSet)
      [queue removeResidencySet:resSet];
    if (resSet) {
      [resSet endResidency];
      [resSet release];
    }
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_updateBatch(void *obj) {
  struct unixcall_residencyset_update_batch *params = obj;
  if (@available(macOS 15.0, *)) {
    id<MTLResidencySet> resSet = (id<MTLResidencySet>)params->residency_set;
    if (!resSet)
      return STATUS_SUCCESS;
    const obj_handle_t *add_h = WMT_HOSTPTR(params->add_handles.ptr);
    const obj_handle_t *rem_h = WMT_HOSTPTR(params->remove_handles.ptr);
    id<MTLAllocation> stack_buf[256];
    if (params->add_count > 0 && add_h) {
      id<MTLAllocation> *arr = params->add_count <= 256 ? stack_buf : malloc(sizeof(id<MTLAllocation>) * params->add_count);
      uint32_t valid = 0;
      for (uint32_t i = 0; i < params->add_count; i++) {
        if (add_h[i])
          arr[valid++] = (id<MTLAllocation>)add_h[i];
      }
      if (valid > 0)
        [resSet addAllocations:arr count:valid];
      if (arr != stack_buf)
        free(arr);
    }
    if (params->remove_count > 0 && rem_h) {
      id<MTLAllocation> *arr = params->remove_count <= 256 ? stack_buf : malloc(sizeof(id<MTLAllocation>) * params->remove_count);
      uint32_t valid = 0;
      for (uint32_t i = 0; i < params->remove_count; i++) {
        if (rem_h[i])
          arr[valid++] = (id<MTLAllocation>)rem_h[i];
      }
      if (valid > 0)
        [resSet removeAllocations:arr count:valid];
      if (arr != stack_buf)
        free(arr);
    }
    if (params->do_commit)
      [resSet commit];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTCompletionMonitor_wait(void *obj) {
  struct unixcall_completion_monitor_wait *params = obj;
  malt_completion_monitor_t *mon = (malt_completion_monitor_t *)params->monitor;
  struct WMTCompletionRecord *out = WMT_HOSTPTR(params->records.ptr);
  uint32_t max_records = params->max_records;
  uint32_t timeout_ms = params->timeout_ms;
  params->ret_count = 0;
  if (!mon || !out || max_records == 0)
    return STATUS_SUCCESS;

  pthread_mutex_lock(&mon->lock);
  if (mon->count == 0 && !mon->stopped && timeout_ms > 0) {
    struct timespec rel;
    rel.tv_sec = timeout_ms / 1000;
    rel.tv_nsec = (long)(timeout_ms % 1000) * 1000000L;
    pthread_cond_timedwait_relative_np(&mon->cond, &mon->lock, &rel);
  }
  uint32_t n = 0;
  while (mon->count > 0 && n < max_records) {
    out[n++] = mon->ring[mon->head];
    mon->head = (mon->head + 1) % MALT_COMPLETION_RING_CAP;
    mon->count--;
  }
  if (n > 0 && mon->overflowed) {
    out[0].reserved |= WMT_COMPLETION_FLAG_OVERFLOW;
    mon->overflowed = false;
  }
  pthread_mutex_unlock(&mon->lock);
  params->ret_count = n;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_presentDrawable(void *obj) {
  struct unixcall_generic_obj_obj_noret *params = obj;
  id<MTLDrawable> drawable = (id<MTLDrawable>)params->arg;
  malt_attach_scanout_probe(drawable);
  [(id<MTLCommandBuffer>)params->handle presentDrawable:drawable];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_presentDrawableAfterMinimumDuration(void *obj) {
  struct unixcall_generic_obj_obj_double_noret *params = obj;
  id<MTLDrawable> drawable = (id<MTLDrawable>)params->arg0;
  malt_attach_scanout_probe(drawable);
  [(id<MTLCommandBuffer>)params->handle presentDrawable:drawable
                                   afterMinimumDuration:params->arg1];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsFamily(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle supportsFamily:(MTLGPUFamily)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsBCTextureCompression(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle supportsBCTextureCompression];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsTextureSampleCount(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle supportsTextureSampleCount:params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_hasUnifiedMemory(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle hasUnifiedMemory];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCaptureManager_sharedCaptureManager(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = (obj_handle_t)[MTLCaptureManager sharedCaptureManager];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCaptureManager_startCapture(void *obj) {
  struct unixcall_mtlcapturemanager_startcapture *params = obj;
  MTLCaptureDescriptor *desc = [[MTLCaptureDescriptor alloc] init];
  const struct WMTCaptureInfo *info = WMT_HOSTPTR(params->info.ptr);
  desc.destination = (MTLCaptureDestination)info->destination;
  desc.captureObject = (id)info->capture_object;
  NSString *path_str = [[NSString alloc] initWithCString:WMT_HOSTPTR(info->output_url.ptr) encoding:NSUTF8StringEncoding];
  NSURL *url = [[NSURL alloc] initFileURLWithPath:path_str];
  desc.outputURL = url;
  [(MTLCaptureManager *)params->capture_manager startCaptureWithDescriptor:desc error:nil];
  [url release];
  [path_str release];
  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCaptureManager_stopCapture(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  [(MTLCaptureManager *)params->handle stopCapture];
  return STATUS_SUCCESS;
}

#include <signal.h>

void
temp_handler(int signum) {
  fprintf(stderr, "received signal %d in temp_handler(), and it may cause problem!\n", signum);
}

static const int SIGNALS[] = {
    SIGHUP,
    SIGINT,
    SIGTERM,
    SIGUSR2,
    SIGILL,
    SIGTRAP,
    SIGABRT,
    SIGFPE,
    SIGBUS,
    SIGSEGV,
    SIGQUIT
#ifdef SIGSYS
    ,
    SIGSYS
#endif
#ifdef SIGXCPU
    ,
    SIGXCPU
#endif
#ifdef SIGXFSZ
    ,
    SIGXFSZ
#endif
#ifdef SIGEMT
    ,
    SIGEMT
#endif
    ,
    SIGUSR1
#ifdef SIGINFO
    ,
    SIGINFO
#endif
};

static NTSTATUS
_MTLDevice_newTemporalScaler(void *obj) {
  struct unixcall_mtldevice_newfxtemporalscaler *params = obj;
  MTLFXTemporalScalerDescriptor *desc = [[MTLFXTemporalScalerDescriptor alloc] init];
  const struct WMTFXTemporalScalerInfo *info = WMT_HOSTPTR(params->info.ptr);
  desc.colorTextureFormat = to_metal_pixel_format(info->color_format);
  desc.outputTextureFormat = to_metal_pixel_format(info->output_format);
  desc.depthTextureFormat = to_metal_pixel_format(info->depth_format);
  desc.motionTextureFormat = to_metal_pixel_format(info->motion_format);
  desc.inputWidth = info->input_width;
  desc.inputHeight = info->input_height;
  desc.outputWidth = info->output_width;
  desc.outputHeight = info->output_height;
  desc.inputContentMaxScale = info->input_content_max_scale;
  desc.inputContentMinScale = info->input_content_min_scale;
  desc.inputContentPropertiesEnabled = info->input_content_properties_enabled;
  #if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    desc.requiresSynchronousInitialization = info->requires_synchronous_initialization;
  }
  #endif
  desc.autoExposureEnabled = info->auto_exposure;

  struct sigaction old_action[sizeof(SIGNALS) / sizeof(int)], new_action;
  if (@available(macOS 16, *)) {} else {
    new_action.sa_handler = temp_handler;
    sigemptyset(&new_action.sa_mask);
    new_action.sa_flags = 0;
    for (unsigned int i = 0; i < sizeof(SIGNALS) / sizeof(int); i++)
      sigaction(SIGNALS[i], &new_action, &old_action[i]);
  }

  params->ret = (obj_handle_t)[desc newTemporalScalerWithDevice:(id<MTLDevice>)params->device];

  if (@available(macOS 16, *)) {} else {
    for (unsigned int i = 0; i < sizeof(SIGNALS) / sizeof(int); i++)
      sigaction(SIGNALS[i], &old_action[i], NULL);
  }

  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSpatialScaler(void *obj) {
  struct unixcall_mtldevice_newfxspatialscaler *params = obj;
  MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
  const struct WMTFXSpatialScalerInfo *info = WMT_HOSTPTR(params->info.ptr);
  desc.colorTextureFormat = to_metal_pixel_format(info->color_format);
  desc.outputTextureFormat = to_metal_pixel_format(info->output_format);
  desc.inputWidth = info->input_width;
  desc.inputHeight = info->input_height;
  desc.outputWidth = info->output_width;
  desc.outputHeight = info->output_height;
  /* FineWine: float back buffers are scRGB, HDR's linear form with values above 1.0; the
   * default (perceptual) mode is for gamma-encoded 0-1 values. */
  if (desc.colorTextureFormat == MTLPixelFormatRGBA16Float || desc.colorTextureFormat == MTLPixelFormatRGBA32Float ||
      desc.colorTextureFormat == MTLPixelFormatRG11B10Float)
    desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
  params->ret = (obj_handle_t)[desc newSpatialScalerWithDevice:(id<MTLDevice>)params->device];
  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeTemporalScale(void *obj) {
  struct unixcall_mtlcommandbuffer_temporal_scale *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->cmdbuf;
  id<MTLFXTemporalScaler> scaler = (id<MTLFXTemporalScaler>)params->scaler;
  scaler.colorTexture = (id<MTLTexture>)params->color;
  scaler.outputTexture = (id<MTLTexture>)params->output;
  scaler.depthTexture = (id<MTLTexture>)params->depth;
  scaler.motionTexture = (id<MTLTexture>)params->motion;
  scaler.exposureTexture = (id<MTLTexture>)params->exposure;
  scaler.fence = (id<MTLFence>)params->fence;
  const struct WMTFXTemporalScalerProps *props = WMT_HOSTPTR(params->props.ptr);
  scaler.inputContentWidth = props->input_content_width;
  scaler.inputContentHeight = props->input_content_height;
  scaler.reset = props->reset;
  scaler.depthReversed = props->depth_reversed;
  scaler.motionVectorScaleX = props->motion_vector_scale_x;
  scaler.motionVectorScaleY = props->motion_vector_scale_y;
  scaler.jitterOffsetX = props->jitter_offset_x;
  scaler.jitterOffsetY = props->jitter_offset_y;
  scaler.preExposure = props->pre_exposure;
  [scaler encodeToCommandBuffer:cmdbuf];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeSpatialScale(void *obj) {
  struct unixcall_mtlcommandbuffer_spatial_scale *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->cmdbuf;
  id<MTLFXSpatialScaler> scaler = (id<MTLFXSpatialScaler>)params->scaler;
  scaler.colorTexture = (id<MTLTexture>)params->color;
  scaler.outputTexture = (id<MTLTexture>)params->output;
  scaler.fence = (id<MTLFence>)params->fence;
  [scaler encodeToCommandBuffer:cmdbuf];
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_string(void *obj) {
  struct unixcall_nsstring_string *params = obj;
  NSString *str = [NSString stringWithCString:WMT_HOSTPTR(params->buffer_ptr.ptr) encoding:(NSStringEncoding)params->encoding];
  params->ret = (obj_handle_t)str;
  return STATUS_SUCCESS;
}

static NTSTATUS
_NSString_alloc_init(void *obj) {
  struct unixcall_nsstring_string *params = obj;
  NSString *str = [[NSString alloc] initWithCString:WMT_HOSTPTR(params->buffer_ptr.ptr) encoding:(NSStringEncoding)params->encoding];
  params->ret = (obj_handle_t)str;
  return STATUS_SUCCESS;
}

static bool
developer_hud_uses_metric_service(void) {
  NSOperatingSystemVersion version = [NSProcessInfo processInfo].operatingSystemVersion;
  return version.majorVersion >= 27;
}

static NTSTATUS
_DeveloperHUDProperties_instance(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  Class cls = objc_lookUpClass(
      developer_hud_uses_metric_service()
          ? "MTLHUDService"
          : "_CADeveloperHUDProperties"
  );
  params->ret =
      (obj_handle_t)((id(*)(id, SEL))objc_msgSend)((id)cls, @selector(instance));
  return STATUS_SUCCESS;
}

static NTSTATUS
_DeveloperHUDProperties_addLabel(void *obj) {
  struct unixcall_generic_obj_obj_obj_uint64_ret *params = obj;
  if (developer_hud_uses_metric_service()) {
    params->ret =
        ((bool (*)(id, SEL, id, id, id, id, uint32_t, uint32_t, uint32_t, uint64_t))objc_msgSend)(
            (id)params->handle,
            @selector(insertMetric:after:name:unit:nameColor:valueColor:visualType:options:),
            (id)params->arg0,
            (id)params->arg1,
            @"",
            @"",
            UINT32_MAX,
            UINT32_MAX,
            1u,
            0u
        );
  } else {
    params->ret =
        ((bool (*)(id, SEL, id, id))objc_msgSend)(
            (id)params->handle,
            @selector(addLabel:after:),
            (id)params->arg0,
            (id)params->arg1
        );
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_DeveloperHUDProperties_updateLabel(void *obj) {
  struct unixcall_generic_obj_obj_obj_noret *params = obj;
  ((void (*)(id, SEL, id, id)
  )objc_msgSend)((id)params->handle, @selector(updateLabel:value:), (id)params->arg0, (id)params->arg1);
  return STATUS_SUCCESS;
}

static NTSTATUS
_DeveloperHUDProperties_remove(void *obj) {
  struct unixcall_generic_obj_obj_noret *params = obj;
  ((void (*)(id, SEL, id))objc_msgSend)((id)params->handle, @selector(remove:), (id)params->arg);
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalDrawable_texture(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<CAMetalDrawable>)params->handle texture];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_nextDrawable(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(CAMetalLayer *)params->handle nextDrawable];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsFXSpatialScaler(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [MTLFXSpatialScalerDescriptor supportsDevice:(id<MTLDevice>)params->handle];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_supportsFXTemporalScaler(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [MTLFXTemporalScalerDescriptor supportsDevice:(id<MTLDevice>)params->handle];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_setProps(void *obj) {
  struct unixcall_generic_obj_constptr_noret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  const struct WMTLayerProps *props = WMT_HOSTPTR(params->arg.ptr);
  execute_on_main(^{
    layer.device = (id<MTLDevice>)props->device;
    layer.opaque = props->opaque;
    layer.framebufferOnly = props->framebuffer_only;
    layer.contentsScale = props->contents_scale;
    layer.displaySyncEnabled = props->display_sync_enabled;
    layer.drawableSize = CGSizeMake(props->drawable_width, props->drawable_height);
    layer.pixelFormat = to_metal_pixel_format(props->pixel_format);
    if (props->maximum_drawable_count == 2 || props->maximum_drawable_count == 3)
      layer.maximumDrawableCount = props->maximum_drawable_count;
    {
      int win_fs = -1;
      long max_hz = 0;
      id owner = layer.delegate;
      if ([owner isKindOfClass:[NSView class]]) {
        NSWindow *win = [(NSView *)owner window];
        if (win) {
          win_fs = (win.styleMask & NSWindowStyleMaskFullScreen) ? 1 : 0;
          if (win.screen)
            max_hz = (long)win.screen.maximumFramesPerSecond;
        }
      }
      if (max_hz <= 0 && [NSScreen mainScreen])
        max_hz = (long)[[NSScreen mainScreen] maximumFramesPerSecond];
      uint32_t flags = 0;
      if (malt_layer_has_hud_active(layer))
        flags |= WMTLayerPresentFlagHUDActive;
      if (win_fs == 1)
        flags |= WMTLayerPresentFlagFullscreen;
      pthread_mutex_lock(&malt_scanout_lock);
      malt_layer_telemetry_t *lt = malt_find_or_alloc_telemetry_locked((uintptr_t)layer, true);
      if (lt) {
        lt->screen_max_fps = max_hz > 0 ? (uint32_t)max_hz : 60u;
        lt->flags = flags;
      }
      pthread_mutex_unlock(&malt_scanout_lock);

      if (malt_present_trace_enabled()) {
        int comp_alpha = -1;
        SEL sel = @selector(compositesAlpha);
        if ([layer respondsToSelector:sel])
          comp_alpha = ((BOOL (*)(id, SEL))objc_msgSend)(layer, sel) ? 1 : 0;
        fprintf(stderr,
                "[dxmt-present] layer setProps: %.0fx%.0f scale=%.2f fmt=%lu opaque=%d fbOnly=%d displaySync=%d maxDrawables=%lu compAlpha=%d winFS=%d screenMaxHz=%ld hud=%d edr=%d\n",
                layer.drawableSize.width, layer.drawableSize.height, layer.contentsScale,
                (unsigned long)layer.pixelFormat, (int)layer.isOpaque, (int)layer.framebufferOnly,
                (int)layer.displaySyncEnabled, (unsigned long)layer.maximumDrawableCount,
                comp_alpha, win_fs, max_hz, (int)((flags & WMTLayerPresentFlagHUDActive) != 0),
                (int)layer.wantsExtendedDynamicRangeContent);
        fflush(stderr);
      }
    }
  });
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_getProps(void *obj) {
  struct unixcall_generic_obj_ptr_noret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  struct WMTLayerProps *props = WMT_HOSTPTR(params->arg.ptr);
  props->device = (obj_handle_t)layer.device;
  props->opaque = layer.opaque;
  props->framebuffer_only = layer.framebufferOnly;
  props->contents_scale = layer.contentsScale;
  props->display_sync_enabled = layer.displaySyncEnabled;
  props->drawable_height = layer.drawableSize.height;
  props->drawable_width = layer.drawableSize.width;
  props->pixel_format = layer.pixelFormat;
  props->maximum_drawable_count = (uint32_t)layer.maximumDrawableCount;
  {
    /* FineWine: how many display pixels the layer covers, which is not its drawable size
     * when a program renders smaller than its window (or Wine's Retina mode is off). */
    CGSize size = layer.bounds.size;
    CGFloat scale = 0;
    id owner = layer.delegate;
    if ([owner isKindOfClass:[NSView class]])
      scale = [[(NSView *)owner window] backingScaleFactor];
    if (scale <= 0)
      scale = [[NSScreen mainScreen] backingScaleFactor];
    if (scale <= 0)
      scale = 1;
    props->native_width = size.width * scale;
    props->native_height = size.height * scale;
    /* FineWine: with upscaling switched off the layer is said to have no size of its own,
     * and a swap chain then leaves its picture to the window server as it always did. */
    if (!finewine_upscaling_wanted())
      props->native_width = props->native_height = 0;
  }
  return STATUS_SUCCESS;
}

typedef struct macdrv_opaque_metal_device *macdrv_metal_device;
typedef struct macdrv_opaque_metal_view *macdrv_metal_view;
typedef struct macdrv_opaque_metal_layer *macdrv_metal_layer;
typedef struct macdrv_opaque_view *macdrv_view;
typedef struct macdrv_opaque_window *macdrv_window;
typedef struct macdrv_opaque_window_data *macdrv_window_data;
typedef struct opaque_window_surface *window_surface;
typedef struct opaque_HWND *HWND;
struct macdrv_win_data {
  HWND hwnd; /* hwnd that this private data belongs to */
  macdrv_window cocoa_window;
  macdrv_view cocoa_view;
  macdrv_view client_cocoa_view;
};

struct macdrv_functions_t {
  void (*macdrv_init_display_devices)(BOOL);
  struct macdrv_win_data *(*get_win_data)(HWND hwnd);
  void (*release_win_data)(struct macdrv_win_data *data);
  macdrv_window (*macdrv_get_cocoa_window)(HWND hwnd, BOOL require_on_screen);
  macdrv_metal_device (*macdrv_create_metal_device)(void);
  void (*macdrv_release_metal_device)(macdrv_metal_device d);
  macdrv_metal_view (*macdrv_view_create_metal_view)(macdrv_view v, macdrv_metal_device d);
  macdrv_metal_layer (*macdrv_view_get_metal_layer)(macdrv_metal_view v);
  void (*macdrv_view_release_metal_view)(macdrv_metal_view v);
  void (*on_main_thread)(dispatch_block_t b);
};

#include <pthread.h>
#include <stdlib.h>

struct dxmt_metal_view_entry {
  macdrv_view client_view;
  macdrv_metal_view metal_view;
  macdrv_metal_layer metal_layer;
  unsigned int refcount;
};

static pthread_mutex_t dxmt_metal_view_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct dxmt_metal_view_entry *dxmt_metal_views = NULL;
static size_t dxmt_metal_view_count = 0;
static size_t dxmt_metal_view_cap = 0;

static NTSTATUS
_CreateMetalViewFromHWND(void *obj) {
  struct unixcall_create_metal_view_from_hwnd *params = obj;

  struct macdrv_win_data *(*pfn_get_win_data)(HWND hwnd) = NULL;
  void (*pfn_release_win_data)(struct macdrv_win_data *data) = NULL;
  macdrv_metal_view (*pfn_macdrv_view_create_metal_view)(macdrv_view v, macdrv_metal_device d) = NULL;
  macdrv_metal_layer (*pfn_macdrv_view_get_metal_layer)(macdrv_metal_view v) = NULL;

  struct macdrv_functions_t *macdrv_functions;
  if ((macdrv_functions = dlsym(RTLD_DEFAULT, "macdrv_functions"))) {
    pfn_get_win_data = macdrv_functions->get_win_data;
    pfn_release_win_data = macdrv_functions->release_win_data;
    pfn_macdrv_view_create_metal_view = macdrv_functions->macdrv_view_create_metal_view;
    pfn_macdrv_view_get_metal_layer = macdrv_functions->macdrv_view_get_metal_layer;
  } else {
    pfn_get_win_data = dlsym(RTLD_DEFAULT, "get_win_data");
    pfn_release_win_data = dlsym(RTLD_DEFAULT, "release_win_data");
    pfn_macdrv_view_create_metal_view = dlsym(RTLD_DEFAULT, "macdrv_view_create_metal_view");
    pfn_macdrv_view_get_metal_layer = dlsym(RTLD_DEFAULT, "macdrv_view_get_metal_layer");
  }

  if (pfn_get_win_data && pfn_release_win_data && pfn_macdrv_view_create_metal_view &&
      pfn_macdrv_view_get_metal_layer) {
    struct macdrv_win_data *win_data = pfn_get_win_data((HWND)params->hwnd);
    if (win_data && win_data->client_cocoa_view) {
      macdrv_view client_view = win_data->client_cocoa_view;
      macdrv_metal_view view = NULL;
      macdrv_metal_layer layer = NULL;

      /* winemac.drv's newMetalViewWithDevice: returns a per-view singleton without retaining
       * it, while macdrv_view_release_metal_view detaches and releases it. Refcount by
       * client_cocoa_view so swapchain recreation on the same window does not orphan the
       * live swapchain's Metal view. */
      pthread_mutex_lock(&dxmt_metal_view_mutex);
      for (size_t i = 0; i < dxmt_metal_view_count; i++) {
        if (dxmt_metal_views[i].client_view == client_view) {
          dxmt_metal_views[i].refcount++;
          view = dxmt_metal_views[i].metal_view;
          layer = dxmt_metal_views[i].metal_layer;
          break;
        }
      }
      pthread_mutex_unlock(&dxmt_metal_view_mutex);

      if (!view) {
        view = pfn_macdrv_view_create_metal_view(client_view, (macdrv_metal_device)params->device);
        if (view) {
          layer = pfn_macdrv_view_get_metal_layer(view);
          pthread_mutex_lock(&dxmt_metal_view_mutex);
          size_t existing = dxmt_metal_view_count;
          for (size_t i = 0; i < dxmt_metal_view_count; i++) {
            if (dxmt_metal_views[i].client_view == client_view || dxmt_metal_views[i].metal_view == view) {
              existing = i;
              break;
            }
          }
          if (existing < dxmt_metal_view_count) {
            dxmt_metal_views[existing].refcount++;
            view = dxmt_metal_views[existing].metal_view;
            layer = dxmt_metal_views[existing].metal_layer;
          } else {
            if (dxmt_metal_view_count == dxmt_metal_view_cap) {
              size_t new_cap = dxmt_metal_view_cap ? dxmt_metal_view_cap * 2 : 16;
              struct dxmt_metal_view_entry *grown =
                  realloc(dxmt_metal_views, new_cap * sizeof(*dxmt_metal_views));
              if (grown) {
                dxmt_metal_views = grown;
                dxmt_metal_view_cap = new_cap;
              }
            }
            if (dxmt_metal_view_count < dxmt_metal_view_cap) {
              dxmt_metal_views[dxmt_metal_view_count++] = (struct dxmt_metal_view_entry){
                  .client_view = client_view,
                  .metal_view = view,
                  .metal_layer = layer,
                  .refcount = 1,
              };
            }
          }
          pthread_mutex_unlock(&dxmt_metal_view_mutex);
        }
      }

      params->ret_view = (obj_handle_t)view;
      params->ret_layer = (obj_handle_t)layer;
    }
    if (win_data)
      pfn_release_win_data(win_data);
  }

  return STATUS_SUCCESS;
}

static NTSTATUS
_ReleaseMetalView(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  macdrv_metal_view view = (macdrv_metal_view)params->handle;
  if (!view)
    return STATUS_SUCCESS;

  bool should_release = true;
  uintptr_t released_layer_key = 0;
  pthread_mutex_lock(&dxmt_metal_view_mutex);
  for (size_t i = 0; i < dxmt_metal_view_count; i++) {
    if (dxmt_metal_views[i].metal_view == view) {
      if (dxmt_metal_views[i].refcount > 1) {
        dxmt_metal_views[i].refcount--;
        should_release = false;
      } else {
        released_layer_key = (uintptr_t)dxmt_metal_views[i].metal_layer;
        dxmt_metal_views[i] = dxmt_metal_views[--dxmt_metal_view_count];
      }
      break;
    }
  }
  pthread_mutex_unlock(&dxmt_metal_view_mutex);

  if (!should_release)
    return STATUS_SUCCESS;

  if (released_layer_key) {
    pthread_mutex_lock(&malt_scanout_lock);
    for (int i = 0; i < MALT_MAX_TELEMETRY_LAYERS; i++) {
      if (malt_layer_telemetry[i].layer_key == released_layer_key) {
        memset(&malt_layer_telemetry[i], 0, sizeof(malt_layer_telemetry[i]));
        break;
      }
    }
    pthread_mutex_unlock(&malt_scanout_lock);
  }

  void (*pfn_macdrv_view_release_metal_view)(macdrv_metal_view v) = NULL;

  struct macdrv_functions_t *macdrv_functions;
  if ((macdrv_functions = dlsym(RTLD_DEFAULT, "macdrv_functions"))) {
    pfn_macdrv_view_release_metal_view = macdrv_functions->macdrv_view_release_metal_view;
  } else {
    pfn_macdrv_view_release_metal_view = dlsym(RTLD_DEFAULT, "macdrv_view_release_metal_view");
  }

  if (pfn_macdrv_view_release_metal_view)
    pfn_macdrv_view_release_metal_view(view);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50Initialize(void *args) {
  struct sm50_initialize_params *params = args;

  params->ret =
      SM50Initialize(params->bytecode, params->bytecode_size, params->shader, params->reflection, params->error);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50Destroy(void *args) {
  struct sm50_destroy_params *params = args;

  SM50Destroy(params->shader);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50Compile(void *args) {
  struct sm50_compile_params *params = args;

  FW_COMPILE(params->ret = SM50Compile(params->shader, params->args, params->func_name, params->bitcode, params->error));

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50GetCompiledBitcode(void *args) {
  struct sm50_get_compiled_bitcode_params *params = args;

  SM50GetCompiledBitcode(params->bitcode, params->data_out);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50DestroyBitcode(void *args) {
  struct sm50_destroy_bitcode_params *params = args;

  SM50DestroyBitcode(params->bitcode);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50GetErrorMessage(void *args) {
  struct sm50_get_error_message_params *params = args;

  params->ret_size = SM50GetErrorMessage(params->error, params->buffer, params->buffer_size);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50FreeError(void *args) {
  struct sm50_free_error_params *params = args;

  SM50FreeError(params->error);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileTessellationPipelineHull(void *args) {
  struct sm50_compile_tessellation_pipeline_hull_params *params = args;

  FW_COMPILE(params->ret = SM50CompileTessellationPipelineHull(
                 params->vertex, params->hull, params->hull_args, params->func_name, params->bitcode, params->error
             ));

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileTessellationPipelineDomain(void *args) {
  struct sm50_compile_tessellation_pipeline_domain_params *params = args;

  FW_COMPILE(params->ret = SM50CompileTessellationPipelineDomain(
                 params->hull, params->domain, params->domain_args, params->func_name, params->bitcode, params->error
             ));

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileGeometryPipelineVertex(void *args) {
  struct sm50_compile_geometry_pipeline_vertex_params *params = args;

  FW_COMPILE(params->ret = SM50CompileGeometryPipelineVertex(
                 params->vertex, params->geometry, params->vertex_args, params->func_name, params->bitcode, params->error
             ));

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50CompileGeometryPipelineGeometry(void *args) {
  struct sm50_compile_geometry_pipeline_geometry_params *params = args;

  FW_COMPILE(params->ret = SM50CompileGeometryPipelineGeometry(
                 params->vertex, params->geometry, params->geometry_args, params->func_name, params->bitcode, params->error
             ));

  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandEncoder_setLabel(void *args) {
  struct unixcall_generic_obj_obj_noret *params = args;
  [(id<MTLCommandEncoder>)params->handle setLabel:(NSString *)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_setShouldMaximizeConcurrentCompilation(void *args) {
  struct unixcall_generic_obj_uint64_noret *params = args;
  [(id<MTLDevice>)params->handle setShouldMaximizeConcurrentCompilation:(BOOL)params->arg];
  return STATUS_SUCCESS;
}

static NTSTATUS
thunk_SM50GetArgumentsInfo(void *args) {
  struct sm50_get_arguments_info_params *params = args;
  SM50GetArgumentsInfo(params->shader, params->constant_buffers, params->arguments);
  return STATUS_SUCCESS;
}

static inline void *
UInt32ToPtr(uint32_t v) {
  return wmt_host_ptr((void *)(uint64_t)v);
}

#ifndef DXMT_NATIVE

static NTSTATUS
thunk32_SM50Initialize(void *args) {
  struct sm50_initialize_params32 *params = args;

  params->ret = SM50Initialize(
      UInt32ToPtr(params->bytecode), params->bytecode_size, UInt32ToPtr(params->shader),
      UInt32ToPtr(params->reflection), UInt32ToPtr(params->error)
  );

  return STATUS_SUCCESS;
}

struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t num_output_slots;
  uint32_t num_elements;
  uint32_t strides[4];
  uint32_t elements;
};

struct SM50_SHADER_COMMON_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  enum SM50_SHADER_METAL_VERSION metal_version;
  enum SM50_SHADER_FLAG flag;
};

struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
};

struct SM50_SHADER_IA_INPUT_LAYOUT_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  enum SM50_INDEX_BUFFER_FORMAT index_buffer_format;
  uint32_t slot_mask;
  uint32_t num_elements;
  uint32_t elements;
};

struct SM50_SHADER_PSO_PIXEL_SHADER_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t sample_mask;
  bool dual_source_blending;
  bool disable_depth_output;
  uint32_t unorm_output_reg_mask;
  /** MTLPixelFormat */
  uint32_t pixel_formats[8];
};

struct SM50_SHADER_GS_PASS_THROUGH_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  union {
    struct MTL_GEOMETRY_SHADER_PASS_THROUGH Data;
    uint32_t DataEncoded;
  };
  bool RasterizationDisabled;
};

struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  bool strip_topology;
};

struct SM50_SHADER_PSO_TESSELLATOR_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t max_potential_tess_factor;
};

struct SM50_SHADER_ROOT_SIGNATURE_DATA32 {
  uint32_t next;
  enum SM50_SHADER_COMPILATION_ARGUMENT_TYPE type;
  uint32_t bytecode;
  uint32_t bytecode_length;
};

void
sm50_compilation_argument32_convert(
    struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *first_arg, struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32
) {
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *last_arg = first_arg;

  first_arg->type = SM50_SHADER_ARGUMENT_TYPE_MAX;
  first_arg->next = NULL;

  while (args32) {
    switch (args32->type) {
    case SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT: {
      struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA32 *src = (void *)args32;
      struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA *data =
          malloc(sizeof(struct SM50_SHADER_EMULATE_VERTEX_STREAM_OUTPUT_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->num_output_slots = src->num_output_slots;
      data->num_elements = src->num_elements;
      data->strides[0] = src->strides[0];
      data->strides[1] = src->strides[1];
      data->strides[2] = src->strides[2];
      data->strides[3] = src->strides[3];
      data->elements = UInt32ToPtr(src->elements);
      break;
    }
    case SM50_SHADER_COMMON: {
      struct SM50_SHADER_COMMON_DATA32 *src = (void *)args32;
      struct SM50_SHADER_COMMON_DATA *data = malloc(sizeof(struct SM50_SHADER_COMMON_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->metal_version = src->metal_version;
      data->flags = src->flag;
      break;
    }
    case SM50_SHADER_PSO_PIXEL_SHADER: {
      struct SM50_SHADER_PSO_PIXEL_SHADER_DATA32 *src = (void *)args32;
      struct SM50_SHADER_PSO_PIXEL_SHADER_DATA *data = malloc(sizeof(struct SM50_SHADER_PSO_PIXEL_SHADER_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->unorm_output_reg_mask = src->unorm_output_reg_mask;
      data->disable_depth_output = src->disable_depth_output;
      data->sample_mask = src->sample_mask;
      data->dual_source_blending = src->dual_source_blending;
      memcpy(data->pixel_formats, src->pixel_formats, sizeof(data->pixel_formats));
      break;
    }
    case SM50_SHADER_IA_INPUT_LAYOUT: {
      struct SM50_SHADER_IA_INPUT_LAYOUT_DATA32 *src = (void *)args32;
      struct SM50_SHADER_IA_INPUT_LAYOUT_DATA *data = malloc(sizeof(struct SM50_SHADER_IA_INPUT_LAYOUT_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->slot_mask = src->slot_mask;
      data->index_buffer_format = src->index_buffer_format;
      data->num_elements = src->num_elements;
      data->elements = UInt32ToPtr(src->elements);
      break;
    }
    case SM50_SHADER_GS_PASS_THROUGH: {
      struct SM50_SHADER_GS_PASS_THROUGH_DATA32 *src = (void *)args32;
      struct SM50_SHADER_GS_PASS_THROUGH_DATA *data = malloc(sizeof(struct SM50_SHADER_GS_PASS_THROUGH_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->Data = src->Data;
      data->RasterizationDisabled = src->RasterizationDisabled;
      break;
    }
    case SM50_SHADER_PSO_GEOMETRY_SHADER: {
      struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA32 *src = (void *)args32;
      struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA *data = malloc(sizeof(struct SM50_SHADER_PSO_GEOMETRY_SHADER_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->strip_topology = src->strip_topology;
      break;
    }
    case SM50_SHADER_PSO_TESSELLATOR: {
      struct SM50_SHADER_PSO_TESSELLATOR_DATA32 *src = (void *)args32;
      struct SM50_SHADER_PSO_TESSELLATOR_DATA *data = malloc(sizeof(struct SM50_SHADER_PSO_TESSELLATOR_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->max_potential_tess_factor = src->max_potential_tess_factor;
      break;
    }
    case SM50_SHADER_ROOT_SIGNATURE:
    case SM50_SHADER_ROOT_SIGNATURE2: {
      struct SM50_SHADER_ROOT_SIGNATURE_DATA32 *src = (void *)args32;
      struct SM50_SHADER_ROOT_SIGNATURE_DATA *data = malloc(sizeof(struct SM50_SHADER_ROOT_SIGNATURE_DATA));
      last_arg->next = data;
      last_arg = (void *)data;
      last_arg->next = NULL;
      data->type = src->type;
      data->bytecode = UInt32ToPtr(src->bytecode);
      data->bytecode_length = src->bytecode_length;
      break;
    }
    case SM50_SHADER_ARGUMENT_TYPE_MAX:
      break;
    }
    args32 = UInt32ToPtr(args32->next);
  }
}

void
sm50_compilation_argument32_free(struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *first_arg) {
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *arg = first_arg->next;

  while (arg) {
    struct SM50_SHADER_COMPILATION_ARGUMENT_DATA *next = arg->next;
    free(arg);
    arg = next;
  }
}

static NTSTATUS
thunk32_SM50Compile(void *args) {
  struct sm50_compile_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  FW_COMPILE(params->ret = SM50Compile(
                 params->shader, &first_arg, UInt32ToPtr(params->func_name), UInt32ToPtr(params->bitcode),
                 UInt32ToPtr(params->error)
             ));

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50GetCompiledBitcode(void *args) {
  struct sm50_get_compiled_bitcode_params32 *params = args;

  SM50GetCompiledBitcode(params->bitcode, UInt32ToPtr(params->data_out));

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50GetErrorMessage(void *args) {
  struct sm50_get_error_message_params32 *params = args;

  params->ret_size = SM50GetErrorMessage(params->error, UInt32ToPtr(params->buffer), params->buffer_size);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileTessellationPipelineHull(void *args) {
  struct sm50_compile_tessellation_pipeline_hull_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->hull_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  FW_COMPILE(params->ret = SM50CompileTessellationPipelineHull(
                 params->vertex, params->hull, &first_arg, UInt32ToPtr(params->func_name),
                 UInt32ToPtr(params->bitcode), UInt32ToPtr(params->error)
             ));

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileTessellationPipelineDomain(void *args) {
  struct sm50_compile_tessellation_pipeline_domain_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->domain_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  FW_COMPILE(params->ret = SM50CompileTessellationPipelineDomain(
                 params->hull, params->domain, &first_arg, UInt32ToPtr(params->func_name),
                 UInt32ToPtr(params->bitcode), UInt32ToPtr(params->error)
             ));

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileGeometryPipelineVertex(void *args) {
  struct sm50_compile_geometry_pipeline_vertex_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->vertex_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  FW_COMPILE(params->ret = SM50CompileGeometryPipelineVertex(
                 params->vertex, params->geometry, &first_arg, UInt32ToPtr(params->func_name),
                 UInt32ToPtr(params->bitcode), UInt32ToPtr(params->error)
             ));

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50CompileGeometryPipelineGeometry(void *args) {
  struct sm50_compile_geometry_pipeline_geometry_params32 *params = args;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA first_arg;
  struct SM50_SHADER_COMPILATION_ARGUMENT_DATA32 *args32 = UInt32ToPtr(params->geometry_args);
  sm50_compilation_argument32_convert(&first_arg, args32);

  FW_COMPILE(params->ret = SM50CompileGeometryPipelineGeometry(
                 params->vertex, params->geometry, &first_arg, UInt32ToPtr(params->func_name),
                 UInt32ToPtr(params->bitcode), UInt32ToPtr(params->error)
             ));

  sm50_compilation_argument32_free(&first_arg);

  return STATUS_SUCCESS;
}

static NTSTATUS
thunk32_SM50GetArgumentsInfo(void *args) {
  struct sm50_get_arguments_info_params32 *params = args;

  SM50GetArgumentsInfo(params->shader, UInt32ToPtr(params->constant_buffers), UInt32ToPtr(params->arguments));

  return STATUS_SUCCESS;
}
#endif /* DXMT_NATIVE */

static NTSTATUS
_MTLCommandBuffer_error(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle error];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_logs(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLCommandBuffer>)params->handle logs];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLLogContainer_enumerate(void *obj) {
  struct unixcall_enumerate *params = obj;
  uint64_t count = 0;
  uint64_t read = 0;
  id *buffer = WMT_HOSTPTR(params->buffer.ptr);
  for (id _ in (id<MTLLogContainer>)params->enumerable) {
    if (count >= params->start) {
      if (count < params->start + params->buffer_size) {
        buffer[count - params->start] = _;
        read++;
      } else {
        break;
      }
    }
    count++;
  }
  params->ret_read = read;
  return STATUS_SUCCESS;
}

CFStringRef
GetColorSpaceName(enum WMTColorSpace colorspace) {
  switch (colorspace) {
  case WMTColorSpaceSRGB:
    return kCGColorSpaceSRGB;
  case WMTColorSpaceSRGBLinear:
  case WMTColorSpaceHDR_scRGB:
    return kCGColorSpaceExtendedLinearSRGB;
  case WMTColorSpaceBT2020:
    return kCGColorSpaceITUR_2020_sRGBGamma;
  case WMTColorSpaceHDR_PQ:
    return kCGColorSpaceITUR_2100_PQ;
  default:
    return nil;
  }
}

static NTSTATUS
_CGColorSpace_checkColorSpaceSupported(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = false;
  CFStringRef name = GetColorSpaceName((enum WMTColorSpace)params->handle);
  if (!name)
    return STATUS_SUCCESS;
  CGColorSpaceRef ref = CGColorSpaceCreateWithName(name);
  if (!ref)
    return STATUS_SUCCESS;
  CGColorSpaceRelease(ref);
  params->ret = true;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MetalLayer_setColorSpace(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  enum WMTColorSpace colorspace = params->arg;
  CFStringRef name = GetColorSpaceName(colorspace);
  params->ret = false;
  if (!name)
    return STATUS_SUCCESS;
  CGColorSpaceRef ref = CGColorSpaceCreateWithName(name);
  if (!ref)
    return STATUS_SUCCESS;
  execute_on_main(^{
    layer.colorspace = ref;
    layer.wantsExtendedDynamicRangeContent = WMT_COLORSPACE_IS_HDR(colorspace);
    CGColorSpaceRelease(ref);
    /* FineWine: what the layer was given, for tests (tests/runtime/hdr-swapchain.c). */
    if (getenv("FINEWINE_HDR_LOG"))
      fprintf(stderr, "finewine-hdr: dxmt layer colorspace %d format %lu edr %d\n", (int)colorspace,
              (unsigned long)layer.pixelFormat, (int)layer.wantsExtendedDynamicRangeContent);
  });
  params->ret = true;
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTGetPrimaryDisplayId(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = CGMainDisplayID();
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTGetSecondaryDisplayId(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  params->ret = kCGNullDirectDisplay;

  uint32_t count = 0;
  CGGetOnlineDisplayList(0, NULL, &count);

  if (count == 0)
    return STATUS_SUCCESS;

  CGDirectDisplayID main_display = CGMainDisplayID();
  CGDirectDisplayID displays[count];
  CGGetOnlineDisplayList(count, displays, &count);

  for (uint32_t i = 0; i < count; i++) {
    CGDirectDisplayID id = displays[i];
    if (id == main_display)
      continue;
    if (CGDisplayMirrorsDisplay(id) != kCGNullDirectDisplay)
      continue;
    params->ret = id;
    break;
  }

  return STATUS_SUCCESS;
}

typedef struct icc_XYZ_t {
  uint32_t sig;      // 0x205a5958
  uint32_t reserved; // 0
  int32_t x;
  int32_t y;
  int32_t z;
} icc_XYZ_t;

bool
GetChromaticity_xy(ColorSyncProfileRef profile, CFStringRef tag, float *out_x, float *out_y) {
  CFDataRef tag_data = ColorSyncProfileCopyTag(profile, tag);
  if (!tag_data)
    return false;
  if (CFDataGetLength(tag_data) != sizeof(icc_XYZ_t)) {
    CFRelease(tag_data);
    return false;
  }
  icc_XYZ_t *data = (icc_XYZ_t *)CFDataGetBytePtr(tag_data);
  if (data->sig != 0x205a5958)
    return false;
  double X = (int32_t)__builtin_bswap32(data->x) / 65536.0;
  double Y = (int32_t)__builtin_bswap32(data->y) / 65536.0;
  double Z = (int32_t)__builtin_bswap32(data->z) / 65536.0;
  *out_x = X / (X + Y + Z);
  *out_y = Y / (X + Y + Z);
  CFRelease(tag_data);
  return true;
}

bool
GetDisplayColorGamut(ColorSyncProfileRef profile, struct WMTDisplayDescription *desc_out) {
  return GetChromaticity_xy(
             profile, kColorSyncSigMediaWhitePointTag, &desc_out->white_points[0], &desc_out->white_points[1]
         ) &&
         GetChromaticity_xy(
             profile, kColorSyncSigRedColorantTag, &desc_out->red_primaries[0], &desc_out->red_primaries[1]
         ) &&
         GetChromaticity_xy(
             profile, kColorSyncSigGreenColorantTag, &desc_out->green_primaries[0], &desc_out->green_primaries[1]
         ) &&
         GetChromaticity_xy(
             profile, kColorSyncSigBlueColorantTag, &desc_out->blue_primaries[0], &desc_out->blue_primaries[1]
         );
}

NSScreen *
GetNSScreenForDisplayID(CGDirectDisplayID display_id) {
  for (NSScreen *screen in [NSScreen screens]) {
    CGDirectDisplayID id = [[[screen deviceDescription] objectForKey:@"NSScreenNumber"] unsignedIntValue];
    if (id == display_id) {
      return screen;
    }
  }
  return nil;
}

/* FineWine: the colour gamut of each display, kept until a display or a profile changes.
 *
 * ColorSyncProfileCreateWithDisplayID asks a system service about the display each time, and a
 * DXGI output is made anew by every EnumOutputs and GetContainingOutput, which some games call
 * every frame. An entry counts only while its generation is the current one; the callbacks
 * below, which macOS runs on the main thread, just start a new generation. The generation is
 * read before ColorSync is asked, so a change during the question leaves the answer stale. */
struct fw_display_gamut {
  CGDirectDisplayID display_id;
  uint64_t generation; /* 0: unused */
  struct WMTDisplayDescription desc; /* only the colours; the EDR values are asked for each time */
};

static struct fw_display_gamut fw_gamuts[8];
static unsigned fw_gamut_next;
static pthread_mutex_t fw_gamut_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t fw_gamut_generation = 1;

static void
fw_gamut_display_changed(CGDirectDisplayID display, CGDisplayChangeSummaryFlags flags, void *user) {
  atomic_fetch_add(&fw_gamut_generation, 1);
}

/* A new profile is heard of from AppKit: ColorSync's own notification for it
 * (kColorSyncDisplayDeviceProfilesNotification) is not delivered on macOS 27. Wine's Mac driver
 * runs the NSApplication these come from. */
static void
fw_gamut_watch_changes(void) {
  static dispatch_once_t once;
  dispatch_once(&once, ^{
    @autoreleasepool {
    CGDisplayRegisterReconfigurationCallback(fw_gamut_display_changed, NULL);
    for (NSNotificationName name in
         @[ NSScreenColorSpaceDidChangeNotification, NSApplicationDidChangeScreenParametersNotification ])
      [[NSNotificationCenter defaultCenter] addObserverForName:name
                                                        object:nil
                                                         queue:nil
                                                    usingBlock:^(NSNotification *note) {
                                                      atomic_fetch_add(&fw_gamut_generation, 1);
                                                    }];
    }
  });
}

static void
fw_get_display_gamut(CGDirectDisplayID display_id, struct WMTDisplayDescription *desc_out) {
  const unsigned count = sizeof(fw_gamuts) / sizeof(fw_gamuts[0]);
  fw_gamut_watch_changes();
  uint64_t generation = atomic_load(&fw_gamut_generation);

  pthread_mutex_lock(&fw_gamut_lock);
  for (unsigned i = 0; i < count; i++) {
    if (fw_gamuts[i].generation == generation && fw_gamuts[i].display_id == display_id) {
      *desc_out = fw_gamuts[i].desc;
      pthread_mutex_unlock(&fw_gamut_lock);
      return;
    }
  }
  pthread_mutex_unlock(&fw_gamut_lock);

  /* ColorSync is asked without the lock: it waits for another process. */
  struct fw_display_gamut gamut = {.display_id = display_id, .generation = generation};
  ColorSyncProfileRef profile = ColorSyncProfileCreateWithDisplayID(display_id);
  if (!profile || !GetDisplayColorGamut(profile, &gamut.desc)) {
    ColorSyncProfileRef fallback = ColorSyncProfileCreateWithName(kColorSyncGenericRGBProfile);
    if (fallback) {
      GetDisplayColorGamut(fallback, &gamut.desc);
      CFRelease(fallback);
    }
  }

  *desc_out = gamut.desc;

  /* No profile at all may be a passing failure, so that answer is not kept. */
  if (!profile)
    return;
  CFRelease(profile);

  pthread_mutex_lock(&fw_gamut_lock);
  unsigned slot = count;
  for (unsigned i = 0; i < count && slot == count; i++) {
    if (fw_gamuts[i].generation && fw_gamuts[i].display_id == display_id)
      slot = i;
  }
  if (slot == count)
    slot = fw_gamut_next++ % count;
  if (fw_gamuts[slot].display_id != display_id || fw_gamuts[slot].generation <= generation)
    fw_gamuts[slot] = gamut;
  pthread_mutex_unlock(&fw_gamut_lock);
}

static NTSTATUS
_WMTGetDisplayDescription(void *obj) {
  struct unixcall_generic_obj_ptr_noret *params = obj;
  CGDirectDisplayID display_id = params->handle;
  struct WMTDisplayDescription *desc_out = WMT_HOSTPTR(params->arg.ptr);
  fw_get_display_gamut(display_id, desc_out);
  /* The EDR values follow the screen's brightness, so they are always asked for. */
  @autoreleasepool {
  NSScreen *screen = GetNSScreenForDisplayID(display_id);
  if (screen) {
    desc_out->maximum_edr_color_component_value = [screen maximumExtendedDynamicRangeColorComponentValue];
    desc_out->maximum_reference_edr_color_component_value =
        [screen maximumReferenceExtendedDynamicRangeColorComponentValue];
    desc_out->maximum_potential_edr_color_component_value =
        [screen maximumPotentialExtendedDynamicRangeColorComponentValue];
  } else {
    desc_out->maximum_edr_color_component_value = 1.0;
    desc_out->maximum_reference_edr_color_component_value = 0.0;
    desc_out->maximum_potential_edr_color_component_value = 1.0;
  }
  }
  return STATUS_SUCCESS;
}

struct DisplaySetting {
  uint64_t version;
  enum WMTColorSpace colorspace;
  struct WMTHDRMetadata hdr_metadata;
};

struct DisplaySetting g_display_settings[2] = {{0, 0, {}}, {0, 0, {}}};

static NTSTATUS
_MetalLayer_getEDRValue(void *obj) {
  struct unixcall_generic_obj_ptr_noret *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->handle;
  struct WMTEDRValue *value = WMT_HOSTPTR(params->arg.ptr);
  value->maximum_edr_color_component_value = 1.0;
  value->maximum_potential_edr_color_component_value = 1.0;

  if (![layer.delegate isKindOfClass:NSView.class])
    return STATUS_SUCCESS;

  NSView *view = (NSView *)layer.delegate;
  if (!view.window)
    return STATUS_SUCCESS;

  if (!view.window.screen)
    return STATUS_SUCCESS;

  NSScreen *screen = view.window.screen;

  value->maximum_edr_color_component_value =
      layer.wantsExtendedDynamicRangeContent ? screen.maximumExtendedDynamicRangeColorComponentValue : 1.0;
  value->maximum_potential_edr_color_component_value = screen.maximumPotentialExtendedDynamicRangeColorComponentValue;

  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLLibrary_newFunctionWithConstants(void *obj) {
  struct unixcall_mtllibrary_newfunction_with_constants *params = obj;
  id<MTLLibrary> library = (id<MTLLibrary>)params->library;
  NSString *name = [[NSString alloc] initWithCString:(char *)WMT_HOSTPTR(params->name.ptr) encoding:NSUTF8StringEncoding];
  struct WMTFunctionConstant *constants = (struct WMTFunctionConstant *)WMT_HOSTPTR(params->constants.ptr);
  NSError *err = NULL;
  MTLFunctionConstantValues *values = [[MTLFunctionConstantValues alloc] init];
  for (uint64_t i = 0; i < params->num_constants; i++)
    [values setConstantValue:WMT_HOSTPTR(constants[i].data.ptr) type:(MTLDataType)constants[i].type atIndex:constants[i].index];

  id<MTLFunction> fn = [library newFunctionWithName:name constantValues:values error:&err];
#if defined(MAC_OS_VERSION_26_0)
  wmt4_fn_meta_attach(fn, library, name, values);
#endif
  params->ret = (obj_handle_t)fn;
  params->ret_error = (obj_handle_t)[err retain];
  [name release];
  [values release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTQueryDisplaySetting(void *obj) {
  struct unixcall_query_display_setting *params = obj;
  CGDirectDisplayID display_id = params->display_id;
  struct WMTHDRMetadata *value = WMT_HOSTPTR(params->hdr_metadata.ptr);
  params->ret = false;
  struct DisplaySetting *setting = &g_display_settings[display_id == CGMainDisplayID()];
  if (setting->version) {
    *value = setting->hdr_metadata;
    params->colorspace = setting->colorspace;
    params->ret = true;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTUpdateDisplaySetting(void *obj) {
  struct unixcall_update_display_setting *params = obj;
  CGDirectDisplayID display_id = params->display_id;
  const struct WMTHDRMetadata *value = WMT_HOSTPTR(params->hdr_metadata.ptr);
  struct DisplaySetting *setting = &g_display_settings[display_id == CGMainDisplayID()];
  if (value) {
    setting->hdr_metadata = *value;
    setting->colorspace = params->colorspace;
    setting->version++;
  } else {
    setting->version = 0;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTQueryDisplaySettingForLayer(void *obj) {
  struct unixcall_query_display_setting_for_layer *params = obj;
  CAMetalLayer *layer = (CAMetalLayer *)params->layer;
  struct WMTHDRMetadata *hdr_metadata_out = WMT_HOSTPTR(params->hdr_metadata.ptr);

  @autoreleasepool {
  params->version = 0;
  if (![layer.delegate isKindOfClass:NSView.class])
    return STATUS_SUCCESS;

  NSView *view = (NSView *)layer.delegate;
  if (!view.window)
    return STATUS_SUCCESS;

  if (!view.window.screen)
    return STATUS_SUCCESS;

  NSScreen *screen = view.window.screen;
  CGDirectDisplayID id = [[[screen deviceDescription] objectForKey:@"NSScreenNumber"] unsignedIntValue];

  struct DisplaySetting *setting = &g_display_settings[id == CGMainDisplayID()];
  *hdr_metadata_out = setting->hdr_metadata;
  params->version = setting->version;
  params->colorspace = setting->colorspace;
  params->edr_value.maximum_edr_color_component_value =
      layer.wantsExtendedDynamicRangeContent ? screen.maximumExtendedDynamicRangeColorComponentValue : 1.0;
  params->edr_value.maximum_potential_edr_color_component_value =
      screen.maximumPotentialExtendedDynamicRangeColorComponentValue;
  }

  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_encodeWaitForEvent(void *obj) {
  struct unixcall_generic_obj_obj_uint64_noret *params = obj;
  [(id<MTLCommandBuffer>)params->handle encodeWaitForEvent:(id<MTLSharedEvent>)params->arg0 value:params->arg1];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLSharedEvent_signalValue(void *obj) {
  struct unixcall_generic_obj_uint64_noret *params = obj;
  [(id<MTLSharedEvent>)params->handle setSignaledValue:params->arg];
  return STATUS_SUCCESS;
}

#ifndef DXMT_NATIVE

typedef struct {
  _Atomic(CFRunLoopRef) runloop_ref;
  MTLSharedEventListener *shared_listener;
} *shared_event_listener_t;

extern NTSTATUS NtSetEvent(void *handle, void *prev_state);

static NTSTATUS
_MTLSharedEvent_setWin32EventAtValue(void *obj) {
  struct unixcall_mtlsharedevent_setevent *params = obj;
  void *nt_event_handle = (shared_event_listener_t)params->event_handle;
  shared_event_listener_t q = (shared_event_listener_t)params->shared_event_listener;
  [(id<MTLSharedEvent>)params->shared_event
      notifyListener:q->shared_listener
             atValue:params->value
               block:^(id<MTLSharedEvent> _e, uint64_t _v) {
                 // NOTE: must ensure no more notification comes after listener been destroyed.
                 while (!atomic_load_explicit(&q->runloop_ref, memory_order_acquire)) {
#if defined(__x86_64__)
                   _mm_pause();
#elif defined(__aarch64__)
          __asm__ __volatile__("yield");
#endif
                 }
                 CFRunLoopPerformBlock(q->runloop_ref, kCFRunLoopCommonModes, ^{
                   NtSetEvent(nt_event_handle, NULL);
                 });
                 CFRunLoopWakeUp(q->runloop_ref);
               }];
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_start(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  shared_event_listener_t q = (shared_event_listener_t)params->handle;
  CFRunLoopRef uninited = NULL;
  if (q && atomic_compare_exchange_strong(&q->runloop_ref, &uninited, CFRunLoopGetCurrent())) {
    /* Add a dummy source so the runloop stays running */
    CFRunLoopSourceContext source_context = {0};
    CFRunLoopSourceRef source = CFRunLoopSourceCreate(NULL, 0, &source_context);
    CFRunLoopAddSource(q->runloop_ref, source, kCFRunLoopCommonModes);
    CFRunLoopRun();
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_create(void *obj) {
  struct unixcall_generic_obj_ret *params = obj;
  shared_event_listener_t q = malloc(sizeof(*q));
  if (q) {
    q->runloop_ref = NULL;
    q->shared_listener = [[MTLSharedEventListener alloc] init];
  }
  params->ret = (obj_handle_t)q;
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_destroy(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  shared_event_listener_t q = (shared_event_listener_t)params->handle;
  if (q && q->runloop_ref) {
    CFRunLoopStop(q->runloop_ref);
    q->runloop_ref = NULL;
    [q->shared_listener release];
    q->shared_listener = nil;
    free(q);
  }
  return STATUS_SUCCESS;
}

#else
static NTSTATUS
_MTLSharedEvent_setWin32EventAtValue(void *obj) {
  // nop
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_start(void *obj) {
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_create(void *obj) {
  return STATUS_SUCCESS;
}

static NTSTATUS
_SharedEventListener_destroy(void *obj) {
  return STATUS_SUCCESS;
}

#endif

static NTSTATUS
_MTLDevice_newFence(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newFence];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newEvent(void *obj) {
  struct unixcall_generic_obj_obj_ret *params = obj;
  params->ret = (obj_handle_t)[(id<MTLDevice>)params->handle newEvent];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBuffer_updateContents(void *obj) {
  struct unixcall_mtlbuffer_updatecontents *params = obj;
  memcpy((void *)((char *)[(id<MTLBuffer>)params->buffer contents] + params->offset), WMT_HOSTPTR(params->data.ptr), params->length);
  if ([(id<MTLBuffer>)params->buffer storageMode] == MTLStorageModeManaged)
    [(id<MTLBuffer>)params->buffer didModifyRange:NSMakeRange(params->offset, params->length)];
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMTGetOSVersion(void *obj) {
  struct unixcall_get_os_version *params = obj;
  NSOperatingSystemVersion version = [NSProcessInfo processInfo].operatingSystemVersion;
  params->ret_major = version.majorVersion;
  params->ret_minor = version.minorVersion;
  params->ret_patch = version.patchVersion;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newBinaryArchive(void *obj) {
  struct unixcall_mtldevice_newbinaryarchive *params = obj;
  NSString *path_str = NULL;
  NSURL *url = NULL;
  MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
  if (WMT_HOSTPTR(params->url.ptr) != NULL) {
    path_str = [[NSString alloc] initWithCString:WMT_HOSTPTR(params->url.ptr) encoding:NSUTF8StringEncoding];
    url = [[NSURL alloc] initFileURLWithPath:path_str];
    desc.url = url;
  }
  NSError *err = NULL;
  params->ret_archive = (obj_handle_t)[(id<MTLDevice>)params->device newBinaryArchiveWithDescriptor:desc error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [desc release];
  if (url)
    [url release];
  if (path_str)
    [path_str release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLBinaryArchive_serialize(void *obj) {
  struct unixcall_mtlbinaryarchive_serialize *params = obj;
  NSString *path_str = [[NSString alloc] initWithCString:WMT_HOSTPTR(params->url.ptr) encoding:NSUTF8StringEncoding];
  NSURL *url = [[NSURL alloc] initFileURLWithPath:path_str];
  NSError *err = NULL;
  [(id<MTLBinaryArchive>)params->archive serializeToURL:url error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [url release];
  [path_str release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_DispatchData_alloc_init(void *obj) {
  struct unixcall_generic_obj_uint64_obj_ret *params = obj;
  params->ret = (obj_handle_t)dispatch_data_create(wmt_host_ptr((void *)params->handle), params->arg, NULL, NULL);
  return STATUS_SUCCESS;
}

@interface MTLSharedTextureHandle ()

- (MTLSharedTextureHandle *)initWithMachPort:(mach_port_t)port;
- (mach_port_t)createMachPort;

@end

static NTSTATUS
_MTLDevice_newSharedTexture(void *obj) {
  struct unixcall_mtldevice_newtexture *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  struct WMTTextureInfo *info = WMT_HOSTPTR(params->info.ptr);

  if (info->mach_port) {
    MTLSharedTextureHandle *handle = [[MTLSharedTextureHandle alloc] initWithMachPort:info->mach_port];
    id<MTLTexture> ret = [device newSharedTextureWithHandle:handle];
    extract_texture_descriptor(ret, info);
    params->ret = (obj_handle_t)ret;
    info->gpu_resource_id = [ret gpuResourceID]._impl;
    [handle release];
  } else {
    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    fill_texture_descriptor(desc, info);
    id<MTLTexture> ret = [device newSharedTextureWithDescriptor:desc];
    MTLSharedTextureHandle *handle = [ret newSharedTextureHandle];
    params->ret = (obj_handle_t)ret;
    info->gpu_resource_id = [ret gpuResourceID]._impl;
    info->mach_port = [handle createMachPort]; // implicitly add ref to underlying IOSurface
    [handle release];
    [desc release];
  }

  return STATUS_SUCCESS;
}

/* Private API to register a mach port with the bootstrap server */
extern kern_return_t bootstrap_register2(mach_port_t bp, name_t service_name, mach_port_t sp, int flags);

static NTSTATUS
_WMTBootstrapRegister(void *obj) {
  struct unixcall_bootstrap *params = obj;
  mach_port_t rp = params->mach_port;
  mach_port_t bp;

  if (task_get_bootstrap_port(mach_task_self(), &bp) != KERN_SUCCESS)
    return STATUS_UNSUCCESSFUL;
  NTSTATUS ret = bootstrap_register2(bp, params->name, rp, 0) != KERN_SUCCESS ? STATUS_UNSUCCESSFUL : STATUS_SUCCESS;
  mach_port_deallocate(mach_task_self(), bp);
  return ret;
}

static NTSTATUS
_WMTBootstrapLookUp(void *obj) {
  struct unixcall_bootstrap *params = obj;
  mach_port_t rp = 0;
  mach_port_t bp;

  if (task_get_bootstrap_port(mach_task_self(), &bp) != KERN_SUCCESS)
    return STATUS_UNSUCCESSFUL;
  NTSTATUS ret = bootstrap_look_up(bp, params->name, &rp) != KERN_SUCCESS ? STATUS_UNSUCCESSFUL : STATUS_SUCCESS;
  mach_port_deallocate(mach_task_self(), bp);
  params->mach_port = rp;
  return ret;
}

@protocol MTLDeviceSPI <MTLDevice>

- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)machPort;

@end

@interface MTLSharedEventHandle ()

- (mach_port_t)eventPort;

@end

static NTSTATUS
_MTLSharedEvent_createMachPort(void *obj) {
  struct unixcall_mtlsharedevent_createmachport *params = obj;
  id<MTLSharedEvent> event = (id<MTLSharedEvent>)params->event;
  MTLSharedEventHandle *handle = [event newSharedEventHandle];
  mach_port_t port = [handle eventPort];
  
  // The eventPort method returns a send right that's owned by the handle.
  // We need to add our own send right since we're keeping the port but releasing the handle.
  // This increments the send right count so the port remains valid.
  mach_port_mod_refs(mach_task_self(), port, MACH_PORT_RIGHT_SEND, 1);
  
  params->ret_mach_port = port;
  [handle release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newSharedEventWithMachPort(void *obj) {
  struct unixcall_mtldevice_newsharedeventwithmachport *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  id<MTLDeviceSPI> deviceSPI = (id<MTLDeviceSPI>)device;
  params->ret_event = (obj_handle_t)[deviceSPI newSharedEventWithMachPort:params->mach_port];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_registryID(void *obj) {
  struct unixcall_generic_obj_uint64_ret *params = obj;
  params->ret = [(id<MTLDevice>)params->handle registryID];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLSharedEvent_waitUntilSignaledValue(void *obj) {
  struct unixcall_mtlsharedevent_waituntilsignaledvalue *params = obj;
  bool timeout = [(id<MTLSharedEvent>)params->event waitUntilSignaledValue:params->value timeoutMS:params->timeout_ms];
  params->ret_timeout = timeout;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCounterSampleBuffer_newTimestampBuffer(void *obj) {
  struct unixcall_mtlcountersamplebuffer_newtimestampbuffer *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;

  MTLCounterSampleBufferDescriptor *desc = [[MTLCounterSampleBufferDescriptor alloc] init];
  NSArray<id<MTLCounterSet>> *counter_sets = [device counterSets];
  id<MTLCounterSet> timestamp_counter_set = nil;
  for (id<MTLCounterSet> counterSet in counter_sets) {
    if ([counterSet.name isEqualToString:MTLCommonCounterSetTimestamp]) {
      timestamp_counter_set = counterSet;
      break;
    }
  }
  desc.counterSet = timestamp_counter_set;
  desc.sampleCount = params->sample_count;
  desc.storageMode = params->shared ? MTLStorageModeShared : MTLStorageModePrivate;

  NSError *error = nil;
  params->ret = (obj_handle_t)[device newCounterSampleBufferWithDescriptor:desc error:&error];

  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCounterSampleBuffer_resolveCounterRange(void *obj) {
  struct unixcall_mtlcountersamplebuffer_resolvecounterrange *params = obj;
  id<MTLCounterSampleBuffer> sample_buffer = (id<MTLCounterSampleBuffer>)params->sample_buffer;

  NSData *data = [sample_buffer resolveCounterRange:NSMakeRange(params->start, params->len)];
  if (data && WMT_HOSTPTR(params->data_out.ptr)) {
    [data getBytes:WMT_HOSTPTR(params->data_out.ptr) length:params->data_length];
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_blitCommandEncoderWithSampleBuffers(void *obj) {
  struct unixcall_mtlcommandbuffer_blitcommandencoderwithsamplebuffers *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->cmdbuf;
  struct WMTSampleBufferAttachmentInfo *attachments = WMT_HOSTPTR(params->attachments.ptr);

  MTLBlitPassDescriptor *blit_desc = [[MTLBlitPassDescriptor alloc] init];
  for (uint64_t i = 0; i < params->num_attachments; i++) {
    MTLBlitPassSampleBufferAttachmentDescriptor *desc = blit_desc.sampleBufferAttachments[i];
    desc.sampleBuffer = (id<MTLCounterSampleBuffer>)attachments[i].sample_buffer;
    desc.startOfEncoderSampleIndex = attachments[i].start_of_encoder_sample_index;
    desc.endOfEncoderSampleIndex = attachments[i].end_of_encoder_sample_index;
  }

  params->ret = (obj_handle_t)[cmdbuf blitCommandEncoderWithDescriptor:blit_desc];

  [blit_desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandBuffer_property(void *obj) {
  struct unixcall_generic_obj_uint64_uint64_ret *params = obj;
  id<MTLCommandBuffer> cmdbuf = (id<MTLCommandBuffer>)params->handle;
  double ns = 1000000000;
  switch (params->arg) {
  case WMTCommandBufferPropertyKernelStartTime:
    params->ret = (uint64_t)([cmdbuf kernelStartTime] * ns);
    break;
  case WMTCommandBufferPropertyKernelEndTime:
    params->ret = (uint64_t)([cmdbuf kernelEndTime] * ns);
    break;
  case WMTCommandBufferPropertyGPUStartTime:
    params->ret = (uint64_t)([cmdbuf GPUStartTime] * ns);
    break;
  case WMTCommandBufferPropertyGPUEndTime:
    params->ret = (uint64_t)([cmdbuf GPUEndTime] * ns);
    break;
  default:
    params->ret = 0;
    break;
  }
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newTileRenderPipelineState(void *obj) {
  struct unixcall_mtldevice_newrenderpso *params = obj;
  const struct WMTTileRenderPipelineInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLTileRenderPipelineDescriptor *descriptor = [[MTLTileRenderPipelineDescriptor alloc] init];

  for (unsigned i = 0; i < 8; i++) {
    descriptor.colorAttachments[i].pixelFormat = to_metal_pixel_format(info->color_formats[i]);
  }

  for (unsigned i = 0; i < 31; i++) {
    if (info->immutable_tile_buffers & (1 << i))
      descriptor.tileBuffers[i].mutability = MTLMutabilityImmutable;
  }

  descriptor.rasterSampleCount = info->raster_sample_count;
  descriptor.threadgroupSizeMatchesTileSize = info->tgsize_matches_tile_size;


  descriptor.tileFunction = (id<MTLFunction>)info->tile_function;

  MTLPipelineOption options = MTLPipelineOptionNone;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    if (info->num_binary_archives_for_lookup && WMT_HOSTPTR(info->binary_archives_for_lookup.ptr))
      descriptor.binaryArchives = [NSArray arrayWithObjects:(id<MTLBinaryArchive> *)WMT_HOSTPTR(info->binary_archives_for_lookup.ptr)
                                                      count:info->num_binary_archives_for_lookup];
    options = info->fail_on_binary_archive_miss ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone;
  }
#endif
  NSError *err = NULL;
  params->ret_pso = (obj_handle_t)[(id<MTLDevice>)params->device newRenderPipelineStateWithTileDescriptor:descriptor
                                                                                                  options:options
                                                                                               reflection:nil
                                                                                                    error:&err];
  params->ret_error = (obj_handle_t)[err retain];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
  if (@available(macOS 15, *)) {
    if (!err && info->binary_archive_for_serialization) {
      [(id<MTLBinaryArchive>)info->binary_archive_for_serialization
          addTileRenderPipelineFunctionsWithDescriptor:descriptor
                                                 error:&err];
    }
  }
#endif
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newResidencySet(void *obj) {
  struct unixcall_mtldevice_newresidencyset *params = obj;
  NSError *err = NULL;
  MTLResidencySetDescriptor *descriptor = [[MTLResidencySetDescriptor alloc] init];
  descriptor.initialCapacity = params->init_capacity;
  params->ret_set = (obj_handle_t)[(id<MTLDevice>)params->device newResidencySetWithDescriptor:descriptor error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [descriptor release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_addAllocations(void *obj) {
  struct unixcall_mtlresidencyset_addallocations *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->set;
  [set addAllocations:(id<MTLAllocation> const *)WMT_HOSTPTR(params->allocations.ptr) count:params->count];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_removeAllocations(void *obj) {
  struct unixcall_mtlresidencyset_addallocations *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->set;
  [set removeAllocations:(id<MTLAllocation> const *)WMT_HOSTPTR(params->allocations.ptr) count:params->count];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_removeAllAllocations(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->handle;
  [set removeAllAllocations];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLResidencySet_commit(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->handle;
  [set commit];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLCommandQueue_addResidencySet(void *obj) {
  struct unixcall_generic_obj_obj_noret *params = obj;
  id<MTLCommandQueue> queue = (id<MTLCommandQueue>)params->handle;
  id<MTLResidencySet> set = (id<MTLResidencySet>)params->arg;
  [queue addResidencySet:set];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newHeap(void *obj) {
  struct unixcall_mtldevice_newheap *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  struct WMTHeapInfo const *info = WMT_HOSTPTR(params->info.ptr);
  MTLHeapDescriptor *desc = [[MTLHeapDescriptor alloc] init];
  desc.resourceOptions = (MTLResourceOptions)info->options;
  desc.sparsePageSize = (MTLSparsePageSize)info->sparse_page_size;
  desc.type = (MTLHeapType)info->type;
  desc.size = info->size;

  params->ret = (obj_handle_t)[device newHeapWithDescriptor:desc];

  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_heapBufferSizeAndAlign(void *obj) {
  struct unixcall_mtldevice_heapbuffersizeandalign *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  MTLSizeAndAlign ret =
      [device heapBufferSizeAndAlignWithLength:params->length options:(MTLResourceOptions)params->options];
  params->ret_size = ret.size;
  params->ret_align = ret.align;
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_heapTextureSizeAndAlign(void *obj) {
  struct unixcall_mtldevice_heaptexturesizeandalign *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  struct WMTTextureInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
  fill_texture_descriptor(desc, info);
  MTLSizeAndAlign ret = [device heapTextureSizeAndAlignWithDescriptor:desc];
  params->ret_size = ret.size;
  params->ret_align = ret.align;
  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLHeap_newBuffer(void *obj) {
  struct unixcall_mtlheap_newbuffer *params = obj;
  id<MTLHeap> heap = (id<MTLHeap>)params->heap;
  struct WMTBufferInfo *info = WMT_HOSTPTR(params->info.ptr);
  id<MTLBuffer> buffer;
  if (~params->offset == 0)
    buffer = [heap newBufferWithLength:info->length options:(enum MTLResourceOptions)info->options];
  else
    buffer =
        [heap newBufferWithLength:info->length options:(enum MTLResourceOptions)info->options offset:params->offset];
  info->memory.ptr = [heap storageMode] == MTLStorageModePrivate ? NULL : wmt_guest_ptr([buffer contents]);

  params->ret = (obj_handle_t)buffer;
  info->gpu_address = [buffer gpuAddress];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLHeap_newTexture(void *obj) {
  struct unixcall_mtlheap_newtexture *params = obj;
  id<MTLHeap> heap = (id<MTLHeap>)params->heap;
  struct WMTTextureInfo *info = WMT_HOSTPTR(params->info.ptr);
  MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
  fill_texture_descriptor(desc, info);

  id<MTLTexture> ret;
  if (~params->offset == 0)
    ret = [heap newTextureWithDescriptor:desc];
  else
    ret = [heap newTextureWithDescriptor:desc offset:params->offset];
  params->ret = (obj_handle_t)ret;
  info->gpu_resource_id = [ret gpuResourceID]._impl;
  info->mach_port = 0;

  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newIndirectCommandBuffer(void *obj) {
  struct unixcall_mtldevice_newicb *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;

  struct WMTIndirectCommandBufferInfo *info = WMT_HOSTPTR(params->info.ptr);

  MTLIndirectCommandBufferDescriptor *desc = [[MTLIndirectCommandBufferDescriptor alloc] init];

  desc.commandTypes = (MTLIndirectCommandType)info->type;

  desc.maxFragmentBufferBindCount = info->max_fragment_buffer_binding;
  desc.maxKernelBufferBindCount = info->max_kernel_buffer_binding;
  desc.maxKernelThreadgroupMemoryBindCount = info->max_kernel_threadgroup_memory_binding;
  desc.maxMeshBufferBindCount = info->max_mesh_buffer_binding;
  desc.maxObjectBufferBindCount = info->max_object_buffer_binding;
  desc.maxObjectThreadgroupMemoryBindCount = info->max_object_threadgroup_memory_binding;
  desc.maxVertexBufferBindCount = info->max_vertex_buffer_binding;

  desc.inheritBuffers = info->inherit_buffers;
  desc.inheritPipelineState = info->inherit_pso;
  desc.supportDynamicAttributeStride = info->support_dynamic_attribute_stride;
  desc.supportRayTracing = info->support_ray_tracing;

#if 0 // needs macOS 26 SDK, and we don't really use it at the moment
  desc.inheritCullMode = info->inherit_cull_mode;
  desc.inheritDepthBias = info->inherit_depth_bias;
  desc.inheritDepthClipMode = info->inherit_depth_clip_mode;
  desc.inheritDepthStencilState = info->inherit_depth_stencil_state;
  desc.inheritFrontFacingWinding = info->inherit_front_facing;
  desc.inheritTriangleFillMode = info->inherit_fill_mode;
  desc.supportColorAttachmentMapping = info->support_color_attachment_mapping;
#endif

  id<MTLIndirectCommandBuffer> icb =
      [device newIndirectCommandBufferWithDescriptor:desc
                                     maxCommandCount:params->max_count
                                             options:(MTLResourceOptions)params->options];
  params->ret = (obj_handle_t)icb;
  info->gpu_resource_id = [icb gpuResourceID]._impl;
  [desc release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLDevice_newLibraryWithSource(void *obj) {
  struct unixcall_mtldevice_newlibrarywithsource *params = obj;
  id<MTLDevice> device = (id<MTLDevice>)params->device;
  NSString *source =
      [[NSString alloc] initWithBytes:WMT_HOSTPTR(params->source.ptr) length:params->length encoding:NSASCIIStringEncoding];
  NSError *err = NULL;
  MTLCompileOptions * options = [[MTLCompileOptions alloc] init];
  options.languageVersion = MTLLanguageVersion3_1;
  params->ret_library = (obj_handle_t)[device newLibraryWithSource:source options:options error:&err];
  params->ret_error = (obj_handle_t)[err retain];
  [source release];
  [options release];
  return STATUS_SUCCESS;
}

static NTSTATUS
_MTLTexture_getBytes(void *obj) {
  struct unixcall_mtltexture_replaceregion *params = obj;
  [(id<MTLTexture>)params->texture getBytes:WMT_HOSTPTR(params->data.ptr)
                                bytesPerRow:params->bytes_per_row
                              bytesPerImage:params->bytes_per_image
                                 fromRegion:MTLRegionMake3D(
                                                params->origin.x, params->origin.y, params->origin.z,
                                                params->size.width, params->size.height, params->size.depth
                                            )
                                mipmapLevel:params->level
                                      slice:params->slice];
  return STATUS_SUCCESS;
}

/*
 * Definition from cache.c
 */

NTSTATUS _CacheReader_alloc_init(void *obj);
NTSTATUS _CacheReader_get(void *obj);
NTSTATUS _CacheWriter_alloc_init(void *obj);
NTSTATUS _CacheWriter_set(void *obj);
NTSTATUS _WMTSetMetalShaderCachePath(void *obj);

static NTSTATUS
_WMTSetShaderCompileThread(void *obj) {
  (void)obj;
  fw_game_compile_thread = 1;
  return STATUS_SUCCESS;
}

/* ============================================================================
 * Metal 4 Backend (Phase 0 PoC — strictly tail-appended unixcalls 156..159)
 * Activated only when DXMT_METAL4=1/trace on macOS 26+. Legacy Metal 3 path
 * and gfx-dxmt-base ABI remain completely untouched.
 * ============================================================================ */

#if defined(MAC_OS_VERSION_26_0)
#define WMT4_MAX_SLOTS 12
#define WMT4_INLINE_BUF_SIZE (64u * 1024u)
#define WMT4_ALLOC_HIGH_WATER (32u * 1024u * 1024u)
#define WMT4_MAX_WORKERS 8
#define WMT4_DEFAULT_PARALLEL_THRESHOLD 1024u

struct wmt4_temp_buf_list {
  id<MTLBuffer> *items;
  uint32_t count;
  uint32_t cap;
};

struct wmt4_slot {
  id<MTL4CommandAllocator> allocator;
  id<MTL4CommandBuffer> cmdbuf;
  id<MTL4ArgumentTable> vs_table;
  id<MTL4ArgumentTable> fs_table;
  id<MTL4ArgumentTable> obj_table;
  id<MTL4ArgumentTable> mesh_table;
  id<MTL4ArgumentTable> cs_table;
  id<MTLBuffer> inline_buf;
  uint32_t inline_offset;
  struct wmt4_temp_buf_list temp_bufs;
  dispatch_semaphore_t sem;
  _Atomic uint32_t last_error;
  struct wmt4_slot *workers[WMT4_MAX_WORKERS];
  uint32_t workers_init;
  MTL4RenderPassDescriptor *rpd_local;
  uint8_t rpd_color_mask;
  uint8_t rpd_has_depth;
  uint8_t rpd_has_stencil;
};

struct wmt4_rs_table {
  uintptr_t *keys;
  uint32_t cap;
  uint32_t count;
};

struct wmt4_backend {
  id<MTLDevice> device;
  id<MTL4CommandQueue> queue;
  id<MTL4Compiler> fx_compiler;
  id<MTLResidencySet> external_rs;
  id<MTLResidencySet> fallback_rs;
  int fallback_rs_dirty;
  id<MTLResidencySet> temp_rs;
  int temp_rs_dirty;
  id<MTLResidencySet> drawable_rs;
  struct { id<MTLTexture> tex; uint64_t last_submit; } drawable_seen[16];
  uint32_t drawable_seen_count;
  struct wmt4_rs_table rs_seen;
  uint32_t slot_count;
  struct wmt4_slot slots[WMT4_MAX_SLOTS];
  uint64_t submit_count;
  uint64_t parallel_pass_count;
  int parallel_enabled;
  uint32_t parallel_threshold;
  uint64_t pass_count;
  uint64_t split_count;
  uint64_t state_skip_count;
  uint64_t fallback_rs_adds;
  uint64_t max_alloc_bytes;
  _Atomic uint64_t gpu_ns_total;
  _Atomic uint64_t gpu_commit_count;
  MTL4RenderPassDescriptor *rpd_scratch;
  uint8_t rpd_color_mask;
  uint8_t rpd_has_depth;
  uint8_t rpd_has_stencil;
  int debug_rs;
  int trace;
  /* IMP cache for hot Metal 4 draw/binding selectors */
  Class table_cls;
  void (*imp_table_set_addr)(id, SEL, MTLGPUAddress, NSUInteger);
  Class renc_cls;
  void (*imp_renc_set_table)(id, SEL, id, MTLRenderStages);
  void (*imp_renc_set_pso)(id, SEL, id);
  void (*imp_renc_set_dss)(id, SEL, id);
  void (*imp_renc_set_sref)(id, SEL, uint32_t);
  void (*imp_renc_set_vp)(id, SEL, MTLViewport);
  void (*imp_renc_set_sr)(id, SEL, MTLScissorRect);
  void (*imp_renc_draw)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger, NSUInteger);
  void (*imp_renc_draw_idx)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, MTLGPUAddress, NSUInteger, NSUInteger, NSInteger, NSUInteger);
};

struct wmt4_render_state {
  uint32_t vbuf_mask, fbuf_mask, mbuf_mask, obuf_mask, ftex_mask;
  uint64_t vbuf_base[31], fbuf_base[31], mbuf_base[31], obuf_base[31];
  uint64_t voff[31], foff[31], moff[31], ooff[31];
  uint64_t fbytes_addr[31];
  uint32_t fbytes_mask;
  id<MTLTexture> ftex[31];
  id<MTLRenderPipelineState> pso;
  id<MTLDepthStencilState> dss;
  uint8_t has_dss, has_stencil_ref, stencil_ref, has_raster;
  uint8_t fill_mode, cull_mode, depth_clip_mode, winding;
  float depth_bias, slope_scale, depth_bias_clamp;
  uint8_t has_viewports, has_single_viewport, has_scissors, has_single_scissor;
  uint32_t viewport_count, scissor_count;
  const MTLViewport *viewports_ptr;
  MTLViewport single_viewport;
  const MTLScissorRect *scissors_ptr;
  MTLScissorRect single_scissor;
  uint8_t has_blend, has_vis;
  float blend_r, blend_g, blend_b, blend_a;
  uint32_t vis_mode;
  uint64_t vis_offset;
  uint32_t dirty_stages;
};

static inline uint32_t
wmt4_hash_ptr(uintptr_t p) {
  uint64_t x = (uint64_t)p;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return (uint32_t)x;
}

API_AVAILABLE(macos(26.0))
static void
wmt4_cache_table_imps(struct wmt4_backend *b, id<MTL4ArgumentTable> tbl) {
  Class c = object_getClass(tbl);
  if (__builtin_expect(c == b->table_cls, 1))
    return;
  b->table_cls = c;
  b->imp_table_set_addr = (void (*)(id, SEL, MTLGPUAddress, NSUInteger))class_getMethodImplementation(c, @selector(setAddress:atIndex:));
}

API_AVAILABLE(macos(26.0))
static void
wmt4_cache_renc_imps(struct wmt4_backend *b, id<MTL4RenderCommandEncoder> enc) {
  Class c = object_getClass(enc);
  if (__builtin_expect(c == b->renc_cls, 1))
    return;
  b->renc_cls = c;
  b->imp_renc_set_table = (void (*)(id, SEL, id, MTLRenderStages))class_getMethodImplementation(c, @selector(setArgumentTable:atStages:));
  b->imp_renc_set_pso = (void (*)(id, SEL, id))class_getMethodImplementation(c, @selector(setRenderPipelineState:));
  b->imp_renc_set_dss = (void (*)(id, SEL, id))class_getMethodImplementation(c, @selector(setDepthStencilState:));
  b->imp_renc_set_sref = (void (*)(id, SEL, uint32_t))class_getMethodImplementation(c, @selector(setStencilReferenceValue:));
  b->imp_renc_set_vp = (void (*)(id, SEL, MTLViewport))class_getMethodImplementation(c, @selector(setViewport:));
  b->imp_renc_set_sr = (void (*)(id, SEL, MTLScissorRect))class_getMethodImplementation(c, @selector(setScissorRect:));
  b->imp_renc_draw = (void (*)(id, SEL, MTLPrimitiveType, NSUInteger, NSUInteger, NSUInteger, NSUInteger))class_getMethodImplementation(c, @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:));
  b->imp_renc_draw_idx = (void (*)(id, SEL, MTLPrimitiveType, NSUInteger, MTLIndexType, MTLGPUAddress, NSUInteger, NSUInteger, NSInteger, NSUInteger))class_getMethodImplementation(c, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:));
}

static inline void
wmt4_table_set_addr(struct wmt4_backend *b, id<MTL4ArgumentTable> tbl, MTLGPUAddress addr, NSUInteger idx) {
  b->imp_table_set_addr(tbl, @selector(setAddress:atIndex:), addr, idx);
}

API_AVAILABLE(macos(26.0))
static inline void
wmt4_rs_ensure(struct wmt4_backend *b, id<MTLResource> res) {
  if (__builtin_expect(!b->debug_rs, 1))
    return;
  if (!b->fallback_rs || !res)
    return;
  uintptr_t key = (uintptr_t)res;
  if (!b->rs_seen.keys) {
    b->rs_seen.cap = 8192;
    b->rs_seen.keys = calloc(b->rs_seen.cap, sizeof(uintptr_t));
    if (!b->rs_seen.keys)
      return;
  }
  if ((b->rs_seen.count + 1) * 4 >= b->rs_seen.cap * 3) {
    uint32_t new_cap = b->rs_seen.cap * 2;
    uintptr_t *nk = calloc(new_cap, sizeof(uintptr_t));
    if (nk) {
      uint32_t nmask = new_cap - 1;
      for (uint32_t i = 0; i < b->rs_seen.cap; i++) {
        if (!b->rs_seen.keys[i])
          continue;
        uint32_t pos = wmt4_hash_ptr(b->rs_seen.keys[i]) & nmask;
        while (nk[pos])
          pos = (pos + 1) & nmask;
        nk[pos] = b->rs_seen.keys[i];
      }
      free(b->rs_seen.keys);
      b->rs_seen.keys = nk;
      b->rs_seen.cap = new_cap;
    }
  }
  uint32_t mask = b->rs_seen.cap - 1;
  uint32_t pos = wmt4_hash_ptr(key) & mask;
  while (b->rs_seen.keys[pos]) {
    if (b->rs_seen.keys[pos] == key)
      return;
    pos = (pos + 1) & mask;
  }
  b->rs_seen.keys[pos] = key;
  b->rs_seen.count++;
  [b->fallback_rs addAllocation:res];
  b->fallback_rs_dirty = 1;
  b->fallback_rs_adds++;
  if (b->debug_rs && b->fallback_rs_adds <= 32) {
    NSString *lbl = res.label;
    int in_ext = (b->external_rs && [b->external_rs containsAllocation:res]) ? 1 : 0;
    unsigned long long sz = 0;
    if ([res conformsToProtocol:@protocol(MTLBuffer)]) sz = ((id<MTLBuffer>)res).length;
    else if ([res conformsToProtocol:@protocol(MTLTexture)]) sz = ((unsigned long long)((id<MTLTexture>)res).width << 16) | ((id<MTLTexture>)res).height;
    fprintf(stderr, "[dxmt-m4-rs] #%llu inExt=%d class=%s sz=0x%llx label=%s\n",
            (unsigned long long)b->fallback_rs_adds, in_ext,
            class_getName(object_getClass(res)), sz,
            lbl ? lbl.UTF8String : "(nil)");
    fflush(stderr);
  }
}

API_AVAILABLE(macos(26.0))
static void
wmt4_slot_clear_temps(struct wmt4_backend *b, struct wmt4_slot *slot) {
  if (b && b->temp_rs && slot->temp_bufs.count > 0) {
    for (uint32_t i = 0; i < slot->temp_bufs.count; i++)
      [b->temp_rs removeAllocation:slot->temp_bufs.items[i]];
    b->temp_rs_dirty = 1;
  }
  for (uint32_t i = 0; i < slot->temp_bufs.count; i++)
    [slot->temp_bufs.items[i] release];
  slot->temp_bufs.count = 0;
  slot->inline_offset = 0;
}

API_AVAILABLE(macos(26.0))
static MTLGPUAddress
wmt4_alloc_inline_bytes(struct wmt4_backend *b, struct wmt4_slot *slot, const void *src, NSUInteger len) {
  if (!src || len == 0)
    return 0;
  uint32_t aligned_len = (uint32_t)((len + 63u) & ~63u);
  if (slot->inline_buf && slot->inline_offset + aligned_len <= WMT4_INLINE_BUF_SIZE) {
    uint32_t off = slot->inline_offset;
    memcpy((uint8_t *)slot->inline_buf.contents + off, src, len);
    slot->inline_offset += aligned_len;
    return slot->inline_buf.gpuAddress + off;
  }
  id<MTLBuffer> tmp = [b->device newBufferWithBytes:src length:len options:MTLResourceStorageModeShared];
  if (!tmp)
    return 0;
  if (!b->temp_rs) {
    MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
    rsd.label = @"MaltDXMT4TempRS";
    rsd.initialCapacity = 32;
    NSError *err = nil;
    b->temp_rs = [b->device newResidencySetWithDescriptor:rsd error:&err];
    [rsd release];
    if (b->temp_rs)
      [b->queue addResidencySet:b->temp_rs];
  }
  if (b->temp_rs) {
    [b->temp_rs addAllocation:tmp];
    b->temp_rs_dirty = 1;
  }
  if (slot->temp_bufs.count >= slot->temp_bufs.cap) {
    uint32_t ncap = slot->temp_bufs.cap ? slot->temp_bufs.cap * 2 : 8;
    id<MTLBuffer> *ni = realloc(slot->temp_bufs.items, ncap * sizeof(id<MTLBuffer>));
    if (ni) {
      slot->temp_bufs.items = ni;
      slot->temp_bufs.cap = ncap;
    }
  }
  if (slot->temp_bufs.count < slot->temp_bufs.cap) {
    slot->temp_bufs.items[slot->temp_bufs.count++] = tmp;
    return tmp.gpuAddress;
  }
  [tmp release];
  return 0;
}

API_AVAILABLE(macos(26.0))
static MTL4RenderPassDescriptor *
wmt4_fill_rpd_target(
    MTL4RenderPassDescriptor *d, uint8_t *io_cmask, uint8_t *io_hd, uint8_t *io_hs,
    const struct WMTRenderPassInfo *info, int continuation, int suppress_resolve
) {
  uint8_t new_cmask = 0;
  for (unsigned i = 0; i < 8; i++) {
    id<MTLTexture> tex = (id<MTLTexture>)info->colors[i].texture;
    if (!tex) {
      if (*io_cmask & (1u << i)) {
        MTLRenderPassColorAttachmentDescriptor *ca = d.colorAttachments[i];
        ca.texture = nil;
        ca.resolveTexture = nil;
      }
      continue;
    }
    new_cmask |= (uint8_t)(1u << i);
    MTLRenderPassColorAttachmentDescriptor *ca = d.colorAttachments[i];
    ca.clearColor = MTLClearColorMake(
        info->colors[i].clear_color.r, info->colors[i].clear_color.g,
        info->colors[i].clear_color.b, info->colors[i].clear_color.a
    );
    ca.level = info->colors[i].level;
    ca.slice = info->colors[i].slice;
    ca.depthPlane = info->colors[i].depth_plane;
    ca.texture = tex;
    ca.loadAction = continuation ? MTLLoadActionLoad : (MTLLoadAction)info->colors[i].load_action;
    MTLStoreAction sa = (MTLStoreAction)info->colors[i].store_action;
    id<MTLTexture> rtex = (id<MTLTexture>)info->colors[i].resolve_texture;
    if (suppress_resolve) {
      sa = MTLStoreActionStore;
      rtex = nil;
    }
    ca.storeAction = sa;
    ca.resolveTexture = rtex;
    if (rtex) {
      ca.resolveLevel = info->colors[i].resolve_level;
      ca.resolveSlice = info->colors[i].resolve_slice;
      ca.resolveDepthPlane = info->colors[i].resolve_depth_plane;
    }
  }
  *io_cmask = new_cmask;
  if (info->depth.texture) {
    *io_hd = 1;
    MTLRenderPassDepthAttachmentDescriptor *da = d.depthAttachment;
    da.clearDepth = info->depth.clear_depth;
    da.depthPlane = info->depth.depth_plane;
    da.level = info->depth.level;
    da.slice = info->depth.slice;
    da.texture = (id<MTLTexture>)info->depth.texture;
    da.loadAction = continuation ? MTLLoadActionLoad : (MTLLoadAction)info->depth.load_action;
    da.storeAction = suppress_resolve ? MTLStoreActionStore : (MTLStoreAction)info->depth.store_action;
  } else if (*io_hd) {
    *io_hd = 0;
    d.depthAttachment.texture = nil;
  }
  if (info->stencil.texture) {
    *io_hs = 1;
    MTLRenderPassStencilAttachmentDescriptor *sa = d.stencilAttachment;
    sa.clearStencil = info->stencil.clear_stencil;
    sa.depthPlane = info->stencil.depth_plane;
    sa.level = info->stencil.level;
    sa.slice = info->stencil.slice;
    sa.texture = (id<MTLTexture>)info->stencil.texture;
    sa.loadAction = continuation ? MTLLoadActionLoad : (MTLLoadAction)info->stencil.load_action;
    sa.storeAction = suppress_resolve ? MTLStoreActionStore : (MTLStoreAction)info->stencil.store_action;
  } else if (*io_hs) {
    *io_hs = 0;
    d.stencilAttachment.texture = nil;
  }
  d.defaultRasterSampleCount = info->default_raster_sample_count;
  d.renderTargetArrayLength = info->render_target_array_length;
  d.renderTargetHeight = info->render_target_height;
  d.renderTargetWidth = info->render_target_width;
  d.visibilityResultBuffer = (id<MTLBuffer>)info->visibility_buffer;
  d.tileWidth = (info->tile_height && info->tile_width) ? info->tile_width : 0;
  d.tileHeight = (info->tile_height && info->tile_width) ? info->tile_height : 0;
  return d;
}

API_AVAILABLE(macos(26.0))
static inline MTL4RenderPassDescriptor *
wmt4_fill_render_pass_descriptor(struct wmt4_backend *b, const struct WMTRenderPassInfo *info, int continuation, int suppress_resolve) {
  return wmt4_fill_rpd_target(b->rpd_scratch, &b->rpd_color_mask, &b->rpd_has_depth, &b->rpd_has_stencil, info, continuation, suppress_resolve);
}

API_AVAILABLE(macos(26.0))
static void
wmt4_flush_render_tables(struct wmt4_backend *b, struct wmt4_slot *slot, id<MTL4RenderCommandEncoder> enc, struct wmt4_render_state *s) {
  if (!s->dirty_stages)
    return;
  if (s->dirty_stages & MTLRenderStageVertex)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->vs_table, MTLRenderStageVertex);
  if (s->dirty_stages & MTLRenderStageFragment)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->fs_table, MTLRenderStageFragment);
  if (s->dirty_stages & MTLRenderStageObject)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->obj_table, MTLRenderStageObject);
  if (s->dirty_stages & MTLRenderStageMesh)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->mesh_table, MTLRenderStageMesh);
  s->dirty_stages = 0;
}

API_AVAILABLE(macos(26.0))
static void
wmt4_replay_render_state(struct wmt4_backend *b, struct wmt4_slot *slot, id<MTL4RenderCommandEncoder> enc, struct wmt4_render_state *s) {
  if (s->vbuf_mask)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->vs_table, MTLRenderStageVertex);
  if (s->fbuf_mask || s->fbytes_mask || s->ftex_mask)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->fs_table, MTLRenderStageFragment);
  if (s->obuf_mask)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->obj_table, MTLRenderStageObject);
  if (s->mbuf_mask)
    b->imp_renc_set_table(enc, @selector(setArgumentTable:atStages:), slot->mesh_table, MTLRenderStageMesh);
  s->dirty_stages = 0;
  if (s->pso)
    [enc setRenderPipelineState:s->pso];
  if (s->has_dss)
    [enc setDepthStencilState:s->dss];
  if (s->has_stencil_ref)
    [enc setStencilReferenceValue:s->stencil_ref];
  if (s->has_raster) {
    [enc setTriangleFillMode:(MTLTriangleFillMode)s->fill_mode];
    [enc setCullMode:(MTLCullMode)s->cull_mode];
    [enc setDepthClipMode:(MTLDepthClipMode)s->depth_clip_mode];
    [enc setDepthBias:s->depth_bias slopeScale:s->slope_scale clamp:s->depth_bias_clamp];
    [enc setFrontFacingWinding:(MTLWinding)s->winding];
  }
  if (s->has_viewports && s->viewports_ptr)
    [enc setViewports:s->viewports_ptr count:s->viewport_count];
  if (s->has_single_viewport)
    [enc setViewport:s->single_viewport];
  if (s->has_scissors && s->scissors_ptr)
    [enc setScissorRects:s->scissors_ptr count:s->scissor_count];
  if (s->has_single_scissor)
    [enc setScissorRect:s->single_scissor];
  if (s->has_blend)
    [enc setBlendColorRed:s->blend_r green:s->blend_g blue:s->blend_b alpha:s->blend_a];
  if (s->has_vis && s->vis_mode == MTLVisibilityResultModeDisabled)
    [enc setVisibilityResultMode:(MTLVisibilityResultMode)s->vis_mode offset:s->vis_offset];
}

API_AVAILABLE(macos(26.0))
static void
wmt4_encode_render_commands_range(
    struct wmt4_backend *b, struct wmt4_slot *slot,
    const struct WMTRenderPassInfo *rinfo,
    id<MTL4RenderCommandEncoder> *io_enc,
    const struct wmtcmd_base *next,
    const struct wmtcmd_base *stop_at,
    struct wmt4_render_state *s,
    uint32_t remaining_splits,
    uint64_t *local_skip
) {
  id<MTL4RenderCommandEncoder> enc = *io_enc;
  while (next && next != stop_at) {
    switch ((enum WMTRenderCommandType)next->type) {
    default:
      break;
    case WMTRenderCommandNop:
      break;
    case WMTRenderCommandUseResource: {
      struct wmtcmd_render_useresource *body = (struct wmtcmd_render_useresource *)next;
      wmt4_rs_ensure(b, (id<MTLResource>)body->resource);
      break;
    }
    case WMTRenderCommandSplitPass: {
      [enc barrierAfterStages:MTLStageFragment
            beforeQueueStages:(MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment)
            visibilityOptions:MTL4VisibilityOptionDevice];
      [enc endEncoding];
      if (remaining_splits > 0)
        remaining_splits--;
      b->split_count++;
      MTL4RenderPassDescriptor *cont = wmt4_fill_render_pass_descriptor(b, rinfo, 1, remaining_splits > 0 ? 1 : 0);
      enc = [slot->cmdbuf renderCommandEncoderWithDescriptor:cont];
      [enc barrierAfterQueueStages:MTLStageFragment
                      beforeStages:(MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment)
                 visibilityOptions:MTL4VisibilityOptionDevice];
      wmt4_replay_render_state(b, slot, enc, s);
      *io_enc = enc;
      break;
    }
    case WMTRenderCommandMemoryBarrier: {
      struct wmtcmd_render_memory_barrier *body = (struct wmtcmd_render_memory_barrier *)next;
      if (body->stages_after & MTLRenderStageFragment) {
        [enc barrierAfterStages:MTLStageFragment
              beforeQueueStages:(MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment)
              visibilityOptions:MTL4VisibilityOptionDevice];
        [enc endEncoding];
        b->split_count++;
        MTL4RenderPassDescriptor *cont = wmt4_fill_render_pass_descriptor(b, rinfo, 1, remaining_splits > 0 ? 1 : 0);
        enc = [slot->cmdbuf renderCommandEncoderWithDescriptor:cont];
        [enc barrierAfterQueueStages:MTLStageFragment
                        beforeStages:(MTLStageVertex | MTLStageObject | MTLStageMesh | MTLStageFragment)
                   visibilityOptions:MTL4VisibilityOptionDevice];
        wmt4_replay_render_state(b, slot, enc, s);
        *io_enc = enc;
      } else {
        MTLStages a = MTLStageVertex;
        if (body->stages_after & MTLRenderStageObject) a |= MTLStageObject;
        if (body->stages_after & MTLRenderStageMesh) a |= MTLStageMesh;
        MTLStages bf = 0;
        if (body->stages_before & MTLRenderStageVertex) bf |= MTLStageVertex;
        if (body->stages_before & MTLRenderStageObject) bf |= MTLStageObject;
        if (body->stages_before & MTLRenderStageMesh) bf |= MTLStageMesh;
        if (body->stages_before & MTLRenderStageFragment) bf |= MTLStageFragment;
        if (bf)
          [enc barrierAfterEncoderStages:a beforeEncoderStages:bf visibilityOptions:MTL4VisibilityOptionDevice];
      }
      break;
    }
    case WMTRenderCommandSetVertexBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      id<MTLBuffer> buf = (id<MTLBuffer>)body->buffer;
      if (buf) wmt4_rs_ensure(b, buf);
      uint64_t base = buf ? buf.gpuAddress : 0;
      if (body->index < 31) {
        if ((s->vbuf_mask & (1u << body->index)) && s->vbuf_base[body->index] == base && s->voff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->vbuf_mask |= (1u << body->index);
        s->vbuf_base[body->index] = base;
        s->voff[body->index] = body->offset;
        wmt4_table_set_addr(b, slot->vs_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageVertex;
      }
      break;
    }
    case WMTRenderCommandSetVertexBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      if (body->index < 31) {
        if ((s->vbuf_mask & (1u << body->index)) && s->voff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->voff[body->index] = body->offset;
        uint64_t base = s->vbuf_base[body->index];
        wmt4_table_set_addr(b, slot->vs_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageVertex;
      }
      break;
    }
    case WMTRenderCommandSetFragmentBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      id<MTLBuffer> buf = (id<MTLBuffer>)body->buffer;
      if (buf) wmt4_rs_ensure(b, buf);
      uint64_t base = buf ? buf.gpuAddress : 0;
      if (body->index < 31) {
        if ((s->fbuf_mask & (1u << body->index)) && s->fbuf_base[body->index] == base && s->foff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->fbuf_mask |= (1u << body->index);
        s->fbytes_mask &= ~(1u << body->index);
        s->fbuf_base[body->index] = base;
        s->foff[body->index] = body->offset;
        wmt4_table_set_addr(b, slot->fs_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageFragment;
      }
      break;
    }
    case WMTRenderCommandSetFragmentBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      if (body->index < 31) {
        if ((s->fbuf_mask & (1u << body->index)) && s->foff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->foff[body->index] = body->offset;
        uint64_t base = s->fbuf_base[body->index];
        wmt4_table_set_addr(b, slot->fs_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageFragment;
      }
      break;
    }
    case WMTRenderCommandSetObjectBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      id<MTLBuffer> buf = (id<MTLBuffer>)body->buffer;
      if (buf) wmt4_rs_ensure(b, buf);
      uint64_t base = buf ? buf.gpuAddress : 0;
      if (body->index < 31) {
        if ((s->obuf_mask & (1u << body->index)) && s->obuf_base[body->index] == base && s->ooff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->obuf_mask |= (1u << body->index);
        s->obuf_base[body->index] = base;
        s->ooff[body->index] = body->offset;
        wmt4_table_set_addr(b, slot->obj_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageObject;
      }
      break;
    }
    case WMTRenderCommandSetObjectBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      if (body->index < 31) {
        if ((s->obuf_mask & (1u << body->index)) && s->ooff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->ooff[body->index] = body->offset;
        uint64_t base = s->obuf_base[body->index];
        wmt4_table_set_addr(b, slot->obj_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageObject;
      }
      break;
    }
    case WMTRenderCommandSetMeshBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)next;
      id<MTLBuffer> buf = (id<MTLBuffer>)body->buffer;
      if (buf) wmt4_rs_ensure(b, buf);
      uint64_t base = buf ? buf.gpuAddress : 0;
      if (body->index < 31) {
        if ((s->mbuf_mask & (1u << body->index)) && s->mbuf_base[body->index] == base && s->moff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->mbuf_mask |= (1u << body->index);
        s->mbuf_base[body->index] = base;
        s->moff[body->index] = body->offset;
        wmt4_table_set_addr(b, slot->mesh_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageMesh;
      }
      break;
    }
    case WMTRenderCommandSetMeshBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)next;
      if (body->index < 31) {
        if ((s->mbuf_mask & (1u << body->index)) && s->moff[body->index] == body->offset) {
          (*local_skip)++;
          break;
        }
        s->moff[body->index] = body->offset;
        uint64_t base = s->mbuf_base[body->index];
        wmt4_table_set_addr(b, slot->mesh_table, (base ? base + body->offset : 0), body->index);
        s->dirty_stages |= MTLRenderStageMesh;
      }
      break;
    }
    case WMTRenderCommandSetFragmentBytes: {
      struct wmtcmd_render_setbytes *body = (struct wmtcmd_render_setbytes *)next;
      if (body->index < 31) {
        MTLGPUAddress addr = wmt4_alloc_inline_bytes(b, slot, WMT_HOSTPTR(body->bytes.ptr), body->length);
        s->fbytes_mask |= (1u << body->index);
        s->fbuf_mask &= ~(1u << body->index);
        s->fbytes_addr[body->index] = addr;
        [slot->fs_table setAddress:addr atIndex:body->index];
        s->dirty_stages |= MTLRenderStageFragment;
      }
      break;
    }
    case WMTRenderCommandSetFragmentTexture: {
      struct wmtcmd_render_settexture *body = (struct wmtcmd_render_settexture *)next;
      id<MTLTexture> tex = (id<MTLTexture>)body->texture;
      if (tex) wmt4_rs_ensure(b, tex);
      if (body->index < 31) {
        if ((s->ftex_mask & (1u << body->index)) && s->ftex[body->index] == tex) {
          (*local_skip)++;
          break;
        }
        s->ftex_mask |= (1u << body->index);
        s->ftex[body->index] = tex;
        [slot->fs_table setTexture:tex.gpuResourceID atIndex:body->index];
        s->dirty_stages |= MTLRenderStageFragment;
      }
      break;
    }
    case WMTRenderCommandSetPSO: {
      struct wmtcmd_render_setpso *body = (struct wmtcmd_render_setpso *)next;
      id<MTLRenderPipelineState> pso = (id<MTLRenderPipelineState>)body->pso;
      if (s->pso == pso) {
        (*local_skip)++;
        break;
      }
      s->pso = pso;
      b->imp_renc_set_pso(enc, @selector(setRenderPipelineState:), pso);
      break;
    }
    case WMTRenderCommandSetDSSO: {
      struct wmtcmd_render_setdsso *body = (struct wmtcmd_render_setdsso *)next;
      id<MTLDepthStencilState> dss = (id<MTLDepthStencilState>)body->dsso;
      if (!s->has_dss || s->dss != dss) {
        s->has_dss = 1; s->dss = dss;
        b->imp_renc_set_dss(enc, @selector(setDepthStencilState:), dss);
      } else {
        (*local_skip)++;
      }
      if (!s->has_stencil_ref || s->stencil_ref != body->stencil_ref) {
        s->has_stencil_ref = 1; s->stencil_ref = body->stencil_ref;
        b->imp_renc_set_sref(enc, @selector(setStencilReferenceValue:), body->stencil_ref);
      } else {
        (*local_skip)++;
      }
      break;
    }
    case WMTRenderCommandSetDepthStencilState: {
      struct wmtcmd_render_setdepthstencilstate *body = (struct wmtcmd_render_setdepthstencilstate *)next;
      id<MTLDepthStencilState> dss = (id<MTLDepthStencilState>)body->depth_stencil_state;
      if (s->has_dss && s->dss == dss) {
        (*local_skip)++;
        break;
      }
      s->has_dss = 1; s->dss = dss;
      b->imp_renc_set_dss(enc, @selector(setDepthStencilState:), dss);
      break;
    }
    case WMTRenderCommandSetRasterizerState: {
      struct wmtcmd_render_setrasterizerstate *body = (struct wmtcmd_render_setrasterizerstate *)next;
      if (!s->has_raster) {
        s->has_raster = 1;
        s->fill_mode = (uint8_t)body->fill_mode;
        s->cull_mode = (uint8_t)body->cull_mode;
        s->depth_clip_mode = (uint8_t)body->depth_clip_mode;
        s->depth_bias = body->depth_bias;
        s->slope_scale = body->scole_scale;
        s->depth_bias_clamp = body->depth_bias_clamp;
        s->winding = (uint8_t)body->winding;
        [enc setTriangleFillMode:(MTLTriangleFillMode)body->fill_mode];
        [enc setCullMode:(MTLCullMode)body->cull_mode];
        [enc setDepthClipMode:(MTLDepthClipMode)body->depth_clip_mode];
        [enc setDepthBias:body->depth_bias slopeScale:body->scole_scale clamp:body->depth_bias_clamp];
        [enc setFrontFacingWinding:(MTLWinding)body->winding];
        break;
      }
      int any_changed = 0;
      if (s->fill_mode != (uint8_t)body->fill_mode) {
        s->fill_mode = (uint8_t)body->fill_mode;
        [enc setTriangleFillMode:(MTLTriangleFillMode)body->fill_mode];
        any_changed = 1;
      }
      if (s->cull_mode != (uint8_t)body->cull_mode) {
        s->cull_mode = (uint8_t)body->cull_mode;
        [enc setCullMode:(MTLCullMode)body->cull_mode];
        any_changed = 1;
      }
      if (s->depth_clip_mode != (uint8_t)body->depth_clip_mode) {
        s->depth_clip_mode = (uint8_t)body->depth_clip_mode;
        [enc setDepthClipMode:(MTLDepthClipMode)body->depth_clip_mode];
        any_changed = 1;
      }
      if (s->depth_bias != body->depth_bias || s->slope_scale != body->scole_scale ||
          s->depth_bias_clamp != body->depth_bias_clamp) {
        s->depth_bias = body->depth_bias;
        s->slope_scale = body->scole_scale;
        s->depth_bias_clamp = body->depth_bias_clamp;
        [enc setDepthBias:body->depth_bias slopeScale:body->scole_scale clamp:body->depth_bias_clamp];
        any_changed = 1;
      }
      if (s->winding != (uint8_t)body->winding) {
        s->winding = (uint8_t)body->winding;
        [enc setFrontFacingWinding:(MTLWinding)body->winding];
        any_changed = 1;
      }
      if (!any_changed)
        (*local_skip)++;
      break;
    }
    case WMTRenderCommandSetViewports: {
      struct wmtcmd_render_setviewports *body = (struct wmtcmd_render_setviewports *)next;
      const MTLViewport *vps = (const MTLViewport *)WMT_HOSTPTR(body->viewports.ptr);
      if (body->viewport_count == 1 && vps && s->has_single_viewport &&
          memcmp(&s->single_viewport, vps, sizeof(MTLViewport)) == 0) {
        (*local_skip)++;
        break;
      }
      if (s->has_viewports && s->viewport_count == body->viewport_count && vps && s->viewports_ptr &&
          memcmp(s->viewports_ptr, vps, (size_t)body->viewport_count * sizeof(MTLViewport)) == 0) {
        (*local_skip)++;
        break;
      }
      if (body->viewport_count == 1 && vps) {
        s->has_single_viewport = 1; s->has_viewports = 0; s->single_viewport = vps[0];
        b->imp_renc_set_vp(enc, @selector(setViewport:), vps[0]);
      } else {
        s->has_viewports = 1; s->has_single_viewport = 0;
        s->viewports_ptr = vps; s->viewport_count = body->viewport_count;
        [enc setViewports:vps count:body->viewport_count];
      }
      break;
    }
    case WMTRenderCommandSetViewport: {
      struct wmtcmd_render_setviewport *body = (struct wmtcmd_render_setviewport *)next;
      union { struct WMTViewport src; MTLViewport dst; } u = {.src = body->viewport};
      if (s->has_single_viewport && memcmp(&s->single_viewport, &u.dst, sizeof(MTLViewport)) == 0) {
        (*local_skip)++;
        break;
      }
      s->has_single_viewport = 1; s->has_viewports = 0; s->single_viewport = u.dst;
      b->imp_renc_set_vp(enc, @selector(setViewport:), u.dst);
      break;
    }
    case WMTRenderCommandSetScissorRects: {
      struct wmtcmd_render_setscissorrects *body = (struct wmtcmd_render_setscissorrects *)next;
      const MTLScissorRect *srs = (const MTLScissorRect *)WMT_HOSTPTR(body->scissor_rects.ptr);
      if (body->rect_count == 1 && srs && s->has_single_scissor &&
          memcmp(&s->single_scissor, srs, sizeof(MTLScissorRect)) == 0) {
        (*local_skip)++;
        break;
      }
      if (s->has_scissors && s->scissor_count == body->rect_count && srs && s->scissors_ptr &&
          memcmp(s->scissors_ptr, srs, (size_t)body->rect_count * sizeof(MTLScissorRect)) == 0) {
        (*local_skip)++;
        break;
      }
      if (body->rect_count == 1 && srs) {
        s->has_single_scissor = 1; s->has_scissors = 0; s->single_scissor = srs[0];
        b->imp_renc_set_sr(enc, @selector(setScissorRect:), srs[0]);
      } else {
        s->has_scissors = 1; s->has_single_scissor = 0;
        s->scissors_ptr = srs; s->scissor_count = body->rect_count;
        [enc setScissorRects:srs count:body->rect_count];
      }
      break;
    }
    case WMTRenderCommandSetScissorRect: {
      struct wmtcmd_render_setscissorrect *body = (struct wmtcmd_render_setscissorrect *)next;
      union { struct WMTScissorRect src; MTLScissorRect dst; } u = {.src = body->scissor_rect};
      if (s->has_single_scissor && memcmp(&s->single_scissor, &u.dst, sizeof(MTLScissorRect)) == 0) {
        (*local_skip)++;
        break;
      }
      s->has_single_scissor = 1; s->has_scissors = 0; s->single_scissor = u.dst;
      b->imp_renc_set_sr(enc, @selector(setScissorRect:), u.dst);
      break;
    }
    case WMTRenderCommandSetBlendFactorAndStencilRef: {
      struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)next;
      if (!s->has_blend || s->blend_r != body->red || s->blend_g != body->green ||
          s->blend_b != body->blue || s->blend_a != body->alpha) {
        s->has_blend = 1;
        s->blend_r = body->red; s->blend_g = body->green; s->blend_b = body->blue; s->blend_a = body->alpha;
        [enc setBlendColorRed:body->red green:body->green blue:body->blue alpha:body->alpha];
      } else {
        (*local_skip)++;
      }
      if (!s->has_stencil_ref || s->stencil_ref != body->stencil_ref) {
        s->has_stencil_ref = 1; s->stencil_ref = body->stencil_ref;
        b->imp_renc_set_sref(enc, @selector(setStencilReferenceValue:), body->stencil_ref);
      } else {
        (*local_skip)++;
      }
      break;
    }
    case WMTRenderCommandSetBlendFactor: {
      struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)next;
      if (s->has_blend && s->blend_r == body->red && s->blend_g == body->green &&
          s->blend_b == body->blue && s->blend_a == body->alpha) {
        (*local_skip)++;
        break;
      }
      s->has_blend = 1;
      s->blend_r = body->red; s->blend_g = body->green; s->blend_b = body->blue; s->blend_a = body->alpha;
      [enc setBlendColorRed:body->red green:body->green blue:body->blue alpha:body->alpha];
      break;
    }
    case WMTRenderCommandSetStencilRef: {
      struct wmtcmd_render_setstencilref *body = (struct wmtcmd_render_setstencilref *)next;
      if (s->has_stencil_ref && s->stencil_ref == body->stencil_ref) {
        (*local_skip)++;
        break;
      }
      s->has_stencil_ref = 1; s->stencil_ref = body->stencil_ref;
      b->imp_renc_set_sref(enc, @selector(setStencilReferenceValue:), body->stencil_ref);
      break;
    }
    case WMTRenderCommandSetVisibilityMode: {
      struct wmtcmd_render_setvisibilitymode *body = (struct wmtcmd_render_setvisibilitymode *)next;
      s->has_vis = 1; s->vis_mode = body->mode; s->vis_offset = body->offset;
      [enc setVisibilityResultMode:(MTLVisibilityResultMode)body->mode offset:body->offset];
      break;
    }
    case WMTRenderCommandDraw: {
      struct wmtcmd_render_draw *body = (struct wmtcmd_render_draw *)next;
      wmt4_flush_render_tables(b, slot, enc, s);
      b->imp_renc_draw(enc, @selector(drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:),
                       (MTLPrimitiveType)body->primitive_type, body->vertex_start, body->vertex_count,
                       body->instance_count, body->base_instance);
      break;
    }
    case WMTRenderCommandDrawIndexed: {
      struct wmtcmd_render_draw_indexed *body = (struct wmtcmd_render_draw_indexed *)next;
      id<MTLBuffer> ib = (id<MTLBuffer>)body->index_buffer;
      if (ib) wmt4_rs_ensure(b, ib);
      NSUInteger ib_len = (ib && ib.length > body->index_buffer_offset) ? (ib.length - body->index_buffer_offset) : 0;
      wmt4_flush_render_tables(b, slot, enc, s);
      b->imp_renc_draw_idx(enc, @selector(drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferLength:instanceCount:baseVertex:baseInstance:),
                           (MTLPrimitiveType)body->primitive_type, body->index_count, (MTLIndexType)body->index_type,
                           (ib ? ib.gpuAddress + body->index_buffer_offset : 0), ib_len,
                           body->instance_count, body->base_vertex, body->base_instance);
      break;
    }
    case WMTRenderCommandDrawIndirect: {
      struct wmtcmd_render_draw_indirect *body = (struct wmtcmd_render_draw_indirect *)next;
      id<MTLBuffer> ab = (id<MTLBuffer>)body->indirect_args_buffer;
      if (ab) wmt4_rs_ensure(b, ab);
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawPrimitives:(MTLPrimitiveType)body->primitive_type
           indirectBuffer:(ab ? ab.gpuAddress + body->indirect_args_offset : 0)];
      break;
    }
    case WMTRenderCommandDrawIndexedIndirect: {
      struct wmtcmd_render_draw_indexed_indirect *body = (struct wmtcmd_render_draw_indexed_indirect *)next;
      id<MTLBuffer> ib = (id<MTLBuffer>)body->index_buffer;
      id<MTLBuffer> ab = (id<MTLBuffer>)body->indirect_args_buffer;
      if (ib) wmt4_rs_ensure(b, ib);
      if (ab) wmt4_rs_ensure(b, ab);
      NSUInteger ib_len = (ib && ib.length > body->index_buffer_offset) ? (ib.length - body->index_buffer_offset) : 0;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawIndexedPrimitives:(MTLPrimitiveType)body->primitive_type
                       indexType:(MTLIndexType)body->index_type
                     indexBuffer:(ib ? ib.gpuAddress + body->index_buffer_offset : 0)
               indexBufferLength:ib_len
                  indirectBuffer:(ab ? ab.gpuAddress + body->indirect_args_offset : 0)];
      break;
    }
    case WMTRenderCommandDrawMeshThreadgroups: {
      struct wmtcmd_render_draw_meshthreadgroups *body = (struct wmtcmd_render_draw_meshthreadgroups *)next;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroups:MTLSizeMake(body->threadgroup_per_grid.width, body->threadgroup_per_grid.height, body->threadgroup_per_grid.depth)
          threadsPerObjectThreadgroup:MTLSizeMake(body->object_threadgroup_size.width, body->object_threadgroup_size.height, body->object_threadgroup_size.depth)
            threadsPerMeshThreadgroup:MTLSizeMake(body->mesh_threadgroup_size.width, body->mesh_threadgroup_size.height, body->mesh_threadgroup_size.depth)];
      break;
    }
    case WMTRenderCommandDrawMeshThreadgroupsIndirect: {
      struct wmtcmd_render_draw_meshthreadgroups_indirect *body = (struct wmtcmd_render_draw_meshthreadgroups_indirect *)next;
      id<MTLBuffer> ab = (id<MTLBuffer>)body->indirect_args_buffer;
      if (ab) wmt4_rs_ensure(b, ab);
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroupsWithIndirectBuffer:(ab ? ab.gpuAddress + body->indirect_args_offset : 0)
                      threadsPerObjectThreadgroup:MTLSizeMake(body->object_threadgroup_size.width, body->object_threadgroup_size.height, body->object_threadgroup_size.depth)
                        threadsPerMeshThreadgroup:MTLSizeMake(body->mesh_threadgroup_size.width, body->mesh_threadgroup_size.height, body->mesh_threadgroup_size.depth)];
      break;
    }
    case WMTRenderCommandDXMTGeometryDraw: {
      struct wmtcmd_render_dxmt_geometry_draw *body = (struct wmtcmd_render_dxmt_geometry_draw *)next;
      uint64_t base = s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = body->draw_arguments_offset;
      wmt4_table_set_addr(b, slot->obj_table, (base ? base + body->draw_arguments_offset : 0), SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroups:MTLSizeMake(body->warp_count, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      break;
    }
    case WMTRenderCommandDXMTGeometryDrawIndexed: {
      struct wmtcmd_render_dxmt_geometry_draw_indexed *body = (struct wmtcmd_render_dxmt_geometry_draw_indexed *)next;
      id<MTLBuffer> ib = (id<MTLBuffer>)body->index_buffer;
      if (ib) wmt4_rs_ensure(b, ib);
      uint64_t ib_base = ib ? ib.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDEX_BUFFER);
      s->obuf_base[SM50_BINDING_INDEX_INDEX_BUFFER] = ib_base;
      s->ooff[SM50_BINDING_INDEX_INDEX_BUFFER] = body->index_buffer_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ib_base ? ib_base + body->index_buffer_offset : 0), SM50_BINDING_INDEX_INDEX_BUFFER);
      uint64_t da_base = s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = body->draw_arguments_offset;
      wmt4_table_set_addr(b, slot->obj_table, (da_base ? da_base + body->draw_arguments_offset : 0), SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroups:MTLSizeMake(body->warp_count, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      break;
    }
    case WMTRenderCommandDXMTGeometryDrawIndirect: {
      struct wmtcmd_render_dxmt_geometry_draw_indirect *body = (struct wmtcmd_render_dxmt_geometry_draw_indirect *)next;
      id<MTLBuffer> ia = (id<MTLBuffer>)body->indirect_args_buffer;
      id<MTLBuffer> da = (id<MTLBuffer>)body->dispatch_args_buffer;
      id<MTLBuffer> imm = (id<MTLBuffer>)body->imm_draw_arguments;
      if (ia) wmt4_rs_ensure(b, ia);
      if (da) wmt4_rs_ensure(b, da);
      if (imm) wmt4_rs_ensure(b, imm);
      uint64_t ia_base = ia ? ia.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = ia_base;
      s->ooff[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = body->indirect_args_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ia_base ? ia_base + body->indirect_args_offset : 0), SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroupsWithIndirectBuffer:(da ? da.gpuAddress + body->dispatch_args_offset : 0)
                      threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
                        threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      uint64_t imm_base = imm ? imm.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = imm_base;
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = 0;
      wmt4_table_set_addr(b, slot->obj_table, imm_base, SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      break;
    }
    case WMTRenderCommandDXMTGeometryDrawIndexedIndirect: {
      struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect *body = (struct wmtcmd_render_dxmt_geometry_draw_indexed_indirect *)next;
      id<MTLBuffer> ib = (id<MTLBuffer>)body->index_buffer;
      id<MTLBuffer> ia = (id<MTLBuffer>)body->indirect_args_buffer;
      id<MTLBuffer> da = (id<MTLBuffer>)body->dispatch_args_buffer;
      id<MTLBuffer> imm = (id<MTLBuffer>)body->imm_draw_arguments;
      if (ib) wmt4_rs_ensure(b, ib);
      if (ia) wmt4_rs_ensure(b, ia);
      if (da) wmt4_rs_ensure(b, da);
      if (imm) wmt4_rs_ensure(b, imm);
      uint64_t ib_base = ib ? ib.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDEX_BUFFER);
      s->obuf_base[SM50_BINDING_INDEX_INDEX_BUFFER] = ib_base;
      s->ooff[SM50_BINDING_INDEX_INDEX_BUFFER] = body->index_buffer_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ib_base ? ib_base + body->index_buffer_offset : 0), SM50_BINDING_INDEX_INDEX_BUFFER);
      uint64_t ia_base = ia ? ia.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = ia_base;
      s->ooff[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = body->indirect_args_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ia_base ? ia_base + body->indirect_args_offset : 0), SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroupsWithIndirectBuffer:(da ? da.gpuAddress + body->dispatch_args_offset : 0)
                      threadsPerObjectThreadgroup:MTLSizeMake(body->vertex_per_warp, 1, 1)
                        threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
      uint64_t imm_base = imm ? imm.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = imm_base;
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = 0;
      wmt4_table_set_addr(b, slot->obj_table, imm_base, SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      break;
    }
    case WMTRenderCommandDXMTTessellationMeshDraw: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw *)next;
      uint64_t da_base = s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = body->draw_arguments_offset;
      wmt4_table_set_addr(b, slot->obj_table, (da_base ? da_base + body->draw_arguments_offset : 0), SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroups:MTLSizeMake(body->patch_per_mesh_instance, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      break;
    }
    case WMTRenderCommandDXMTTessellationMeshDrawIndexed: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed *)next;
      id<MTLBuffer> ib = (id<MTLBuffer>)body->index_buffer;
      if (ib) wmt4_rs_ensure(b, ib);
      uint64_t ib_base = ib ? ib.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDEX_BUFFER);
      s->obuf_base[SM50_BINDING_INDEX_INDEX_BUFFER] = ib_base;
      s->ooff[SM50_BINDING_INDEX_INDEX_BUFFER] = body->index_buffer_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ib_base ? ib_base + body->index_buffer_offset : 0), SM50_BINDING_INDEX_INDEX_BUFFER);
      uint64_t da_base = s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS];
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = body->draw_arguments_offset;
      wmt4_table_set_addr(b, slot->obj_table, (da_base ? da_base + body->draw_arguments_offset : 0), SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroups:MTLSizeMake(body->patch_per_mesh_instance, body->instance_count, 1)
          threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
            threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      break;
    }
    case WMTRenderCommandDXMTTessellationMeshDrawIndirect: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indirect *)next;
      id<MTLBuffer> ia = (id<MTLBuffer>)body->indirect_args_buffer;
      id<MTLBuffer> da = (id<MTLBuffer>)body->dispatch_args_buffer;
      id<MTLBuffer> imm = (id<MTLBuffer>)body->imm_draw_arguments;
      if (ia) wmt4_rs_ensure(b, ia);
      if (da) wmt4_rs_ensure(b, da);
      if (imm) wmt4_rs_ensure(b, imm);
      uint64_t ia_base = ia ? ia.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = ia_base;
      s->ooff[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = body->indirect_args_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ia_base ? ia_base + body->indirect_args_offset : 0), SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroupsWithIndirectBuffer:(da ? da.gpuAddress + body->dispatch_args_offset : 0)
                      threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
                        threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      uint64_t imm_base = imm ? imm.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = imm_base;
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = 0;
      wmt4_table_set_addr(b, slot->obj_table, imm_base, SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      break;
    }
    case WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect: {
      struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect *body = (struct wmtcmd_render_dxmt_tessellation_mesh_draw_indexed_indirect *)next;
      id<MTLBuffer> ib = (id<MTLBuffer>)body->index_buffer;
      id<MTLBuffer> ia = (id<MTLBuffer>)body->indirect_args_buffer;
      id<MTLBuffer> da = (id<MTLBuffer>)body->dispatch_args_buffer;
      id<MTLBuffer> imm = (id<MTLBuffer>)body->imm_draw_arguments;
      if (ib) wmt4_rs_ensure(b, ib);
      if (ia) wmt4_rs_ensure(b, ia);
      if (da) wmt4_rs_ensure(b, da);
      if (imm) wmt4_rs_ensure(b, imm);
      uint64_t ib_base = ib ? ib.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDEX_BUFFER);
      s->obuf_base[SM50_BINDING_INDEX_INDEX_BUFFER] = ib_base;
      s->ooff[SM50_BINDING_INDEX_INDEX_BUFFER] = body->index_buffer_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ib_base ? ib_base + body->index_buffer_offset : 0), SM50_BINDING_INDEX_INDEX_BUFFER);
      uint64_t ia_base = ia ? ia.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = ia_base;
      s->ooff[SM50_BINDING_INDEX_INDIRECT_ARGUMENTS] = body->indirect_args_offset;
      wmt4_table_set_addr(b, slot->obj_table, (ia_base ? ia_base + body->indirect_args_offset : 0), SM50_BINDING_INDEX_INDIRECT_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc drawMeshThreadgroupsWithIndirectBuffer:(da ? da.gpuAddress + body->dispatch_args_offset : 0)
                      threadsPerObjectThreadgroup:MTLSizeMake(body->threads_per_patch, body->patch_per_group, 1)
                        threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
      uint64_t imm_base = imm ? imm.gpuAddress : 0;
      s->obuf_mask |= (1u << SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = imm_base;
      s->ooff[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = 0;
      wmt4_table_set_addr(b, slot->obj_table, imm_base, SM50_BINDING_INDEX_DRAW_ARGUMENTS);
      s->dirty_stages |= MTLRenderStageObject;
      break;
    }
    case WMTRenderCommandUpdateFence: {
      struct wmtcmd_render_fence_op *body = (struct wmtcmd_render_fence_op *)next;
      MTLStages st = 0;
      if (body->stages & WMTRenderStageVertex) st |= MTLStageVertex;
      if (body->stages & WMTRenderStageObject) st |= MTLStageObject;
      if (body->stages & WMTRenderStageMesh) st |= MTLStageMesh;
      if (body->stages & WMTRenderStageFragment) st |= MTLStageFragment;
      [enc updateFence:(id<MTLFence>)body->fence afterEncoderStages:st];
      break;
    }
    case WMTRenderCommandWaitForFence: {
      struct wmtcmd_render_fence_op *body = (struct wmtcmd_render_fence_op *)next;
      MTLStages st = 0;
      if (body->stages & WMTRenderStageVertex) st |= MTLStageVertex;
      if (body->stages & WMTRenderStageObject) st |= MTLStageObject;
      if (body->stages & WMTRenderStageMesh) st |= MTLStageMesh;
      if (body->stages & WMTRenderStageFragment) st |= MTLStageFragment;
      [enc waitForFence:(id<MTLFence>)body->fence beforeEncoderStages:st];
      break;
    }
    case WMTRenderCommandDispatchThreadsPerTile: {
      struct wmtcmd_render_dispatch_threads_per_tile *body = (struct wmtcmd_render_dispatch_threads_per_tile *)next;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc dispatchThreadsPerTile:MTLSizeMake(body->width, body->height, 1)];
      break;
    }
    case WMTRenderCommandExecuteCommandsInBuffer: {
      struct wmtcmd_render_executecommands *body = (struct wmtcmd_render_executecommands *)next;
      wmt4_flush_render_tables(b, slot, enc, s);
      [enc executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                         withRange:NSMakeRange(body->location, body->length)];
      break;
    }
    }
    next = WMT_HOSTPTR(next->next.ptr);
  }
}

API_AVAILABLE(macos(26.0))

API_AVAILABLE(macos(26.0))
static inline void
wmt4_encode_render_commands(
    struct wmt4_backend *b, struct wmt4_slot *slot,
    const struct WMTRenderPassInfo *rinfo,
    id<MTL4RenderCommandEncoder> *io_enc,
    const struct wmtcmd_base *next,
    struct wmt4_render_state *s,
    uint32_t remaining_splits
) {
  uint64_t local_skip = 0;
  wmt4_encode_render_commands_range(b, slot, rinfo, io_enc, next, NULL, s, remaining_splits, &local_skip);
  b->state_skip_count += local_skip;
}

static void
wmt4_encode_compute_commands(
    struct wmt4_backend *b, struct wmt4_slot *slot,
    id<MTL4ComputeCommandEncoder> enc, const struct wmtcmd_base *next,
    uint64_t argbuf_ga
) {
  MTLSize tg = {0, 0, 0};
  uint64_t cbuf_base[31] = {0};
  if (argbuf_ga) {
    cbuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER] = argbuf_ga;
    cbuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE] = argbuf_ga;
  }
  int dirty = 0;
  while (next) {
    switch ((enum WMTComputeCommandType)next->type) {
    default:
      break;
    case WMTComputeCommandUseResource: {
      struct wmtcmd_compute_useresource *body = (struct wmtcmd_compute_useresource *)next;
      wmt4_rs_ensure(b, (id<MTLResource>)body->resource);
      break;
    }
    case WMTComputeCommandSetPSO: {
      struct wmtcmd_compute_setpso *body = (struct wmtcmd_compute_setpso *)next;
      [enc setComputePipelineState:(id<MTLComputePipelineState>)body->pso];
      tg = MTLSizeMake(body->threadgroup_size.width, body->threadgroup_size.height, body->threadgroup_size.depth);
      break;
    }
    case WMTComputeCommandSetBuffer: {
      struct wmtcmd_compute_setbuffer *body = (struct wmtcmd_compute_setbuffer *)next;
      id<MTLBuffer> buf = (id<MTLBuffer>)body->buffer;
      if (buf) wmt4_rs_ensure(b, buf);
      if (body->index < 31) {
        cbuf_base[body->index] = buf ? buf.gpuAddress : 0;
        [slot->cs_table setAddress:(cbuf_base[body->index] ? cbuf_base[body->index] + body->offset : 0) atIndex:body->index];
        dirty = 1;
      }
      break;
    }
    case WMTComputeCommandSetBufferOffset: {
      struct wmtcmd_compute_setbufferoffset *body = (struct wmtcmd_compute_setbufferoffset *)next;
      if (body->index < 31) {
        uint64_t base = cbuf_base[body->index];
        [slot->cs_table setAddress:(base ? base + body->offset : 0) atIndex:body->index];
        dirty = 1;
      }
      break;
    }
    case WMTComputeCommandSetBytes: {
      struct wmtcmd_compute_setbytes *body = (struct wmtcmd_compute_setbytes *)next;
      if (body->index < 31) {
        MTLGPUAddress addr = wmt4_alloc_inline_bytes(b, slot, WMT_HOSTPTR(body->bytes.ptr), body->length);
        [slot->cs_table setAddress:addr atIndex:body->index];
        dirty = 1;
      }
      break;
    }
    case WMTComputeCommandSetTexture: {
      struct wmtcmd_compute_settexture *body = (struct wmtcmd_compute_settexture *)next;
      id<MTLTexture> tex = (id<MTLTexture>)body->texture;
      if (tex) wmt4_rs_ensure(b, tex);
      if (body->index < 31) {
        [slot->cs_table setTexture:tex.gpuResourceID atIndex:body->index];
        dirty = 1;
      }
      break;
    }
    case WMTComputeCommandDispatch: {
      struct wmtcmd_compute_dispatch *body = (struct wmtcmd_compute_dispatch *)next;
      if (dirty) { [enc setArgumentTable:slot->cs_table]; dirty = 0; }
      [enc dispatchThreadgroups:MTLSizeMake(body->size.width, body->size.height, body->size.depth) threadsPerThreadgroup:tg];
      break;
    }
    case WMTComputeCommandDispatchThreads: {
      struct wmtcmd_compute_dispatch *body = (struct wmtcmd_compute_dispatch *)next;
      if (dirty) { [enc setArgumentTable:slot->cs_table]; dirty = 0; }
      [enc dispatchThreads:MTLSizeMake(body->size.width, body->size.height, body->size.depth) threadsPerThreadgroup:tg];
      break;
    }
    case WMTComputeCommandDispatchIndirect: {
      struct wmtcmd_compute_dispatch_indirect *body = (struct wmtcmd_compute_dispatch_indirect *)next;
      id<MTLBuffer> ab = (id<MTLBuffer>)body->indirect_args_buffer;
      if (ab) wmt4_rs_ensure(b, ab);
      if (dirty) { [enc setArgumentTable:slot->cs_table]; dirty = 0; }
      [enc dispatchThreadgroupsWithIndirectBuffer:(ab ? ab.gpuAddress + body->indirect_args_offset : 0)
                            threadsPerThreadgroup:tg];
      break;
    }
    case WMTComputeCommandMemoryBarrier: {
      [enc barrierAfterEncoderStages:MTLStageDispatch
                 beforeEncoderStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
      break;
    }
    case WMTComputeCommandUpdateFence: {
      struct wmtcmd_compute_fence_op *body = (struct wmtcmd_compute_fence_op *)next;
      [enc updateFence:(id<MTLFence>)body->fence afterEncoderStages:MTLStageDispatch];
      break;
    }
    case WMTComputeCommandWaitForFence: {
      struct wmtcmd_compute_fence_op *body = (struct wmtcmd_compute_fence_op *)next;
      [enc waitForFence:(id<MTLFence>)body->fence beforeEncoderStages:MTLStageDispatch];
      break;
    }
    case WMTComputeCommandExecuteCommandsInBuffer: {
      struct wmtcmd_compute_executecommands *body = (struct wmtcmd_compute_executecommands *)next;
      if (dirty) { [enc setArgumentTable:slot->cs_table]; dirty = 0; }
      [enc executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                         withRange:NSMakeRange(body->location, body->length)];
      break;
    }
    }
    next = WMT_HOSTPTR(next->next.ptr);
  }
}

API_AVAILABLE(macos(26.0))
static void
wmt4_encode_blit_commands(
    struct wmt4_backend *b, id<MTL4ComputeCommandEncoder> enc, const struct wmtcmd_base *next,
    int skip_dst_rs
) {
  while (next) {
    switch ((enum WMTBlitCommandType)next->type) {
    default:
      break;
    case WMTBlitCommandCopyFromBufferToBuffer: {
      struct wmtcmd_blit_copy_from_buffer_to_buffer *body = (struct wmtcmd_blit_copy_from_buffer_to_buffer *)next;
      wmt4_rs_ensure(b, (id<MTLBuffer>)body->src);
      wmt4_rs_ensure(b, (id<MTLBuffer>)body->dst);
      [enc copyFromBuffer:(id<MTLBuffer>)body->src sourceOffset:body->src_offset
                 toBuffer:(id<MTLBuffer>)body->dst destinationOffset:body->dst_offset
                     size:body->copy_length];
      break;
    }
    case WMTBlitCommandCopyFromBufferToTexture: {
      struct wmtcmd_blit_copy_from_buffer_to_texture *body = (struct wmtcmd_blit_copy_from_buffer_to_texture *)next;
      wmt4_rs_ensure(b, (id<MTLBuffer>)body->src);
      wmt4_rs_ensure(b, (id<MTLTexture>)body->dst);
      [enc copyFromBuffer:(id<MTLBuffer>)body->src sourceOffset:body->src_offset
        sourceBytesPerRow:body->bytes_per_row sourceBytesPerImage:body->bytes_per_image
               sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                toTexture:(id<MTLTexture>)body->dst destinationSlice:body->slice destinationLevel:body->level
        destinationOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)];
      break;
    }
    case WMTBlitCommandCopyFromBufferToTextureWithBlitOption: {
      struct wmtcmd_blit_copy_from_buffer_to_texture_withblitoption *body =
          (struct wmtcmd_blit_copy_from_buffer_to_texture_withblitoption *)next;
      wmt4_rs_ensure(b, (id<MTLBuffer>)body->src);
      wmt4_rs_ensure(b, (id<MTLTexture>)body->dst);
      [enc copyFromBuffer:(id<MTLBuffer>)body->src sourceOffset:body->src_offset
        sourceBytesPerRow:body->bytes_per_row sourceBytesPerImage:body->bytes_per_image
               sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                toTexture:(id<MTLTexture>)body->dst destinationSlice:body->slice destinationLevel:body->level
        destinationOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                  options:(MTLBlitOption)body->options];
      break;
    }
    case WMTBlitCommandCopyFromTextureToBuffer: {
      struct wmtcmd_blit_copy_from_texture_to_buffer *body = (struct wmtcmd_blit_copy_from_texture_to_buffer *)next;
      wmt4_rs_ensure(b, (id<MTLTexture>)body->src);
      wmt4_rs_ensure(b, (id<MTLBuffer>)body->dst);
      [enc copyFromTexture:(id<MTLTexture>)body->src sourceSlice:body->slice sourceLevel:body->level
              sourceOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                  toBuffer:(id<MTLBuffer>)body->dst destinationOffset:body->offset
    destinationBytesPerRow:body->bytes_per_row destinationBytesPerImage:body->bytes_per_image];
      break;
    }
    case WMTBlitCommandCopyFromTextureToBufferWithBlitOption: {
      struct wmtcmd_blit_copy_from_texture_to_buffer_withblitoption *body =
          (struct wmtcmd_blit_copy_from_texture_to_buffer_withblitoption *)next;
      wmt4_rs_ensure(b, (id<MTLTexture>)body->src);
      wmt4_rs_ensure(b, (id<MTLBuffer>)body->dst);
      [enc copyFromTexture:(id<MTLTexture>)body->src sourceSlice:body->slice sourceLevel:body->level
              sourceOrigin:MTLOriginMake(body->origin.x, body->origin.y, body->origin.z)
                sourceSize:MTLSizeMake(body->size.width, body->size.height, body->size.depth)
                  toBuffer:(id<MTLBuffer>)body->dst destinationOffset:body->offset
    destinationBytesPerRow:body->bytes_per_row destinationBytesPerImage:body->bytes_per_image
                   options:(MTLBlitOption)body->options];
      break;
    }
    case WMTBlitCommandCopyFromTextureToTexture: {
      struct wmtcmd_blit_copy_from_texture_to_texture *body = (struct wmtcmd_blit_copy_from_texture_to_texture *)next;
      wmt4_rs_ensure(b, (id<MTLTexture>)body->src);
      wmt4_rs_ensure(b, (id<MTLTexture>)body->dst);
      [enc copyFromTexture:(id<MTLTexture>)body->src sourceSlice:body->src_slice sourceLevel:body->src_level
              sourceOrigin:MTLOriginMake(body->src_origin.x, body->src_origin.y, body->src_origin.z)
                sourceSize:MTLSizeMake(body->src_size.width, body->src_size.height, body->src_size.depth)
                 toTexture:(id<MTLTexture>)body->dst destinationSlice:body->dst_slice destinationLevel:body->dst_level
         destinationOrigin:MTLOriginMake(body->dst_origin.x, body->dst_origin.y, body->dst_origin.z)];
      break;
    }
    case WMTBlitCommandCopyTexture: {
      struct wmtcmd_blit_copy_texture *body = (struct wmtcmd_blit_copy_texture *)next;
      wmt4_rs_ensure(b, (id<MTLTexture>)body->src);
      if (!skip_dst_rs)
        wmt4_rs_ensure(b, (id<MTLTexture>)body->dst);
      [enc copyFromTexture:(id<MTLTexture>)body->src toTexture:(id<MTLTexture>)body->dst];
      break;
    }
    case WMTBlitCommandGenerateMipmaps: {
      struct wmtcmd_blit_generate_mipmaps *body = (struct wmtcmd_blit_generate_mipmaps *)next;
      wmt4_rs_ensure(b, (id<MTLTexture>)body->texture);
      [enc generateMipmapsForTexture:(id<MTLTexture>)body->texture];
      break;
    }
    case WMTBlitCommandFillBuffer: {
      struct wmtcmd_blit_fillbuffer *body = (struct wmtcmd_blit_fillbuffer *)next;
      wmt4_rs_ensure(b, (id<MTLBuffer>)body->buffer);
      [enc fillBuffer:(id<MTLBuffer>)body->buffer range:NSMakeRange(body->offset, body->length) value:body->value];
      break;
    }
    case WMTBlitCommandUpdateFence: {
      struct wmtcmd_blit_fence_op *body = (struct wmtcmd_blit_fence_op *)next;
      [enc updateFence:(id<MTLFence>)body->fence afterEncoderStages:MTLStageBlit];
      break;
    }
    case WMTBlitCommandWaitForFence: {
      struct wmtcmd_blit_fence_op *body = (struct wmtcmd_blit_fence_op *)next;
      [enc waitForFence:(id<MTLFence>)body->fence beforeEncoderStages:MTLStageBlit];
      break;
    }
    case WMTBlitCommandResetCommandsInBuffer: {
      struct wmtcmd_blit_resetcommands *body = (struct wmtcmd_blit_resetcommands *)next;
      [enc resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)body->indirect_command_buffer
                       withRange:NSMakeRange(body->location, body->length)];
      break;
    }
    case WMTBlitCommandResolveCounters:
      break;
    }
    next = WMT_HOSTPTR(next->next.ptr);
  }
}
#endif


API_AVAILABLE(macos(26.0))
static struct wmt4_slot *
wmt4_ensure_worker(struct wmt4_backend *b, struct wmt4_slot *parent, uint32_t widx) {
  if (parent->workers[widx])
    return parent->workers[widx];
  struct wmt4_slot *w = calloc(1, sizeof(*w));
  if (!w) return NULL;
  MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
  atd.maxBufferBindCount = 31;
  atd.maxTextureBindCount = 128;
  atd.maxSamplerStateBindCount = 16;
  atd.initializeBindings = YES;
  w->allocator = [b->device newCommandAllocator];
  w->cmdbuf = [b->device newCommandBuffer];
  w->vs_table = [b->device newArgumentTableWithDescriptor:atd error:nil];
  w->fs_table = [b->device newArgumentTableWithDescriptor:atd error:nil];
  w->rpd_local = [[MTL4RenderPassDescriptor alloc] init];
  [atd release];
  parent->workers[widx] = w;
  if (widx + 1 > parent->workers_init)
    parent->workers_init = widx + 1;
  return w;
}

API_AVAILABLE(macos(26.0))
static void
wmt4_free_workers(struct wmt4_backend *b, struct wmt4_slot *slot) {
  for (uint32_t w = 0; w < WMT4_MAX_WORKERS; w++) {
    struct wmt4_slot *wk = slot->workers[w];
    if (!wk) continue;
    wmt4_slot_clear_temps(b, wk);
    free(wk->temp_bufs.items);
    [wk->rpd_local release];
    [wk->fs_table release];
    [wk->vs_table release];
    [wk->cmdbuf release];
    [wk->allocator release];
    free(wk);
    slot->workers[w] = NULL;
  }
  slot->workers_init = 0;
}

API_AVAILABLE(macos(26.0))
static void
wmt4_reset_worker_allocators(struct wmt4_backend *b, struct wmt4_slot *slot) {
  for (uint32_t w = 0; w < slot->workers_init; w++) {
    struct wmt4_slot *wk = slot->workers[w];
    if (!wk) continue;
    wmt4_slot_clear_temps(b, wk);
    uint64_t sz = [wk->allocator allocatedSize];
    if (sz > b->max_alloc_bytes) b->max_alloc_bytes = sz;
    if (__builtin_expect(sz > WMT4_ALLOC_HIGH_WATER, 0)) {
      [wk->allocator release];
      wk->allocator = [b->device newCommandAllocator];
    } else {
      [wk->allocator reset];
    }
  }
}

API_AVAILABLE(macos(26.0))
static inline int
wmt4_is_draw_cmd(enum WMTRenderCommandType t) {
  return t == WMTRenderCommandDraw || t == WMTRenderCommandDrawIndexed ||
         t == WMTRenderCommandDrawIndirect || t == WMTRenderCommandDrawIndexedIndirect;
}

API_AVAILABLE(macos(26.0))
static void
wmt4_populate_tables_from_state(struct wmt4_backend *b, struct wmt4_slot *dst, const struct wmt4_render_state *s) {
  for (uint32_t i = 0; i < 31; i++) {
    if (s->vbuf_mask & (1u << i)) {
      uint64_t base = s->vbuf_base[i];
      wmt4_table_set_addr(b, dst->vs_table, base ? base + s->voff[i] : 0, i);
    }
    if (s->fbuf_mask & (1u << i)) {
      uint64_t base = s->fbuf_base[i];
      wmt4_table_set_addr(b, dst->fs_table, base ? base + s->foff[i] : 0, i);
    }
    if (s->ftex_mask & (1u << i)) {
      id<MTLTexture> tex = s->ftex[i];
      [dst->fs_table setTexture:tex.gpuResourceID atIndex:i];
    }
  }
}

API_AVAILABLE(macos(26.0))
static uint32_t
wmt4_plan_parallel_render(
    struct wmt4_backend *b, const struct WMTBatchPassDesc *p,
    const struct WMTRenderPassInfo *rinfo, const struct wmtcmd_base *cmd_head,
    struct wmt4_render_state init_state,
    const struct wmtcmd_base *seg_start[4], const struct wmtcmd_base *seg_stop[4],
    struct wmt4_render_state seg_state[4]
) {
  if (!b->parallel_enabled || b->debug_rs || !b->renc_cls || !b->table_cls)
    return 0;
  if (p->flags & (WMTBatchFlagHasGeom | WMTBatchFlagHasTess))
    return 0;
  if (rinfo->visibility_buffer)
    return 0;

  uint32_t draw_count = 0;
  const struct wmtcmd_base *cur = cmd_head;
  while (cur) {
    enum WMTRenderCommandType t = (enum WMTRenderCommandType)cur->type;
    if (t == WMTRenderCommandSplitPass || t == WMTRenderCommandMemoryBarrier ||
        t == WMTRenderCommandUpdateFence || t == WMTRenderCommandWaitForFence ||
        t == WMTRenderCommandSetVisibilityMode || t == WMTRenderCommandDispatchThreadsPerTile ||
        t == WMTRenderCommandExecuteCommandsInBuffer || t == WMTRenderCommandSetFragmentBytes ||
        t == WMTRenderCommandDrawMeshThreadgroups || t == WMTRenderCommandDrawMeshThreadgroupsIndirect ||
        t == WMTRenderCommandDXMTGeometryDraw || t == WMTRenderCommandDXMTGeometryDrawIndexed ||
        t == WMTRenderCommandDXMTGeometryDrawIndirect || t == WMTRenderCommandDXMTGeometryDrawIndexedIndirect ||
        t == WMTRenderCommandDXMTTessellationMeshDraw || t == WMTRenderCommandDXMTTessellationMeshDrawIndexed ||
        t == WMTRenderCommandDXMTTessellationMeshDrawIndirect || t == WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect) {
      return 0;
    }
    if (wmt4_is_draw_cmd(t))
      draw_count++;
    cur = WMT_HOSTPTR(cur->next.ptr);
  }
  if (draw_count < b->parallel_threshold)
    return 0;

  uint32_t k = draw_count / 256u;
  if (k < 2) k = 2;
  if (k > 4) k = 4;

  uint32_t split_at[4];
  for (uint32_t s = 0; s < k; s++)
    split_at[s] = (draw_count * s) / k;

  struct wmt4_render_state st = init_state;
  seg_start[0] = cmd_head;
  seg_state[0] = st;
  uint32_t seg_idx = 1;
  uint32_t seen_draws = 0;

  cur = cmd_head;
  while (cur && seg_idx < k) {
    if (seen_draws == split_at[seg_idx]) {
      seg_stop[seg_idx - 1] = cur;
      seg_start[seg_idx] = cur;
      seg_state[seg_idx] = st;
      seg_idx++;
    }
    switch ((enum WMTRenderCommandType)cur->type) {
    case WMTRenderCommandSetVertexBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)cur;
      if (body->index < 31) {
        id<MTLBuffer> buf = (id<MTLBuffer>)body->buffer;
        st.vbuf_mask |= (1u << body->index);
        st.vbuf_base[body->index] = buf ? buf.gpuAddress : 0;
        st.voff[body->index] = body->offset;
      }
      break;
    }
    case WMTRenderCommandSetVertexBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)cur;
      if (body->index < 31) st.voff[body->index] = body->offset;
      break;
    }
    case WMTRenderCommandSetFragmentBuffer: {
      struct wmtcmd_render_setbuffer *body = (struct wmtcmd_render_setbuffer *)cur;
      if (body->index < 31) {
        id<MTLBuffer> buf = (id<MTLBuffer>)body->buffer;
        st.fbuf_mask |= (1u << body->index);
        st.fbytes_mask &= ~(1u << body->index);
        st.fbuf_base[body->index] = buf ? buf.gpuAddress : 0;
        st.foff[body->index] = body->offset;
      }
      break;
    }
    case WMTRenderCommandSetFragmentBufferOffset: {
      struct wmtcmd_render_setbufferoffset *body = (struct wmtcmd_render_setbufferoffset *)cur;
      if (body->index < 31) st.foff[body->index] = body->offset;
      break;
    }
    case WMTRenderCommandSetFragmentTexture: {
      struct wmtcmd_render_settexture *body = (struct wmtcmd_render_settexture *)cur;
      if (body->index < 31) {
        st.ftex_mask |= (1u << body->index);
        st.ftex[body->index] = (id<MTLTexture>)body->texture;
      }
      break;
    }
    case WMTRenderCommandSetPSO:
      st.pso = (id<MTLRenderPipelineState>)((struct wmtcmd_render_setpso *)cur)->pso;
      break;
    case WMTRenderCommandSetDSSO: {
      struct wmtcmd_render_setdsso *body = (struct wmtcmd_render_setdsso *)cur;
      st.has_dss = 1; st.dss = (id<MTLDepthStencilState>)body->dsso;
      st.has_stencil_ref = 1; st.stencil_ref = body->stencil_ref;
      break;
    }
    case WMTRenderCommandSetDepthStencilState:
      st.has_dss = 1;
      st.dss = (id<MTLDepthStencilState>)((struct wmtcmd_render_setdepthstencilstate *)cur)->depth_stencil_state;
      break;
    case WMTRenderCommandSetRasterizerState: {
      struct wmtcmd_render_setrasterizerstate *body = (struct wmtcmd_render_setrasterizerstate *)cur;
      st.has_raster = 1;
      st.fill_mode = (uint8_t)body->fill_mode;
      st.cull_mode = (uint8_t)body->cull_mode;
      st.depth_clip_mode = (uint8_t)body->depth_clip_mode;
      st.depth_bias = body->depth_bias;
      st.slope_scale = body->scole_scale;
      st.depth_bias_clamp = body->depth_bias_clamp;
      st.winding = (uint8_t)body->winding;
      break;
    }
    case WMTRenderCommandSetViewports: {
      struct wmtcmd_render_setviewports *body = (struct wmtcmd_render_setviewports *)cur;
      st.has_viewports = 1; st.has_single_viewport = 0;
      st.viewports_ptr = (const MTLViewport *)WMT_HOSTPTR(body->viewports.ptr);
      st.viewport_count = body->viewport_count;
      break;
    }
    case WMTRenderCommandSetViewport: {
      union { struct WMTViewport src; MTLViewport dst; } u = {.src = ((struct wmtcmd_render_setviewport *)cur)->viewport};
      st.has_single_viewport = 1; st.has_viewports = 0; st.single_viewport = u.dst;
      break;
    }
    case WMTRenderCommandSetScissorRects: {
      struct wmtcmd_render_setscissorrects *body = (struct wmtcmd_render_setscissorrects *)cur;
      st.has_scissors = 1; st.has_single_scissor = 0;
      st.scissors_ptr = (const MTLScissorRect *)WMT_HOSTPTR(body->scissor_rects.ptr);
      st.scissor_count = body->rect_count;
      break;
    }
    case WMTRenderCommandSetScissorRect: {
      union { struct WMTScissorRect src; MTLScissorRect dst; } u = {.src = ((struct wmtcmd_render_setscissorrect *)cur)->scissor_rect};
      st.has_single_scissor = 1; st.has_scissors = 0; st.single_scissor = u.dst;
      break;
    }
    case WMTRenderCommandSetBlendFactorAndStencilRef: {
      struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)cur;
      st.has_blend = 1; st.blend_r = body->red; st.blend_g = body->green; st.blend_b = body->blue; st.blend_a = body->alpha;
      st.has_stencil_ref = 1; st.stencil_ref = body->stencil_ref;
      break;
    }
    case WMTRenderCommandSetBlendFactor: {
      struct wmtcmd_render_setblendcolor *body = (struct wmtcmd_render_setblendcolor *)cur;
      st.has_blend = 1; st.blend_r = body->red; st.blend_g = body->green; st.blend_b = body->blue; st.blend_a = body->alpha;
      break;
    }
    case WMTRenderCommandSetStencilRef:
      st.has_stencil_ref = 1;
      st.stencil_ref = ((struct wmtcmd_render_setstencilref *)cur)->stencil_ref;
      break;
    default:
      break;
    }
    if (wmt4_is_draw_cmd((enum WMTRenderCommandType)cur->type))
      seen_draws++;
    cur = WMT_HOSTPTR(cur->next.ptr);
  }
  seg_stop[seg_idx - 1] = NULL;
  return seg_idx;
}

static NTSTATUS
_WMT4Backend_create(void *obj) {
  struct unixcall_wmt4_create *params = obj;
  params->ret = NULL_OBJECT_HANDLE;
#if defined(MAC_OS_VERSION_26_0)
  if (@available(macOS 26.0, *)) {
    id<MTLDevice> dev = (id<MTLDevice>)params->device;
    if (!dev || ![dev respondsToSelector:@selector(newMTL4CommandQueue)])
      return STATUS_SUCCESS;
    struct wmt4_backend *b = calloc(1, sizeof(*b));
    if (!b)
      return STATUS_SUCCESS;
    b->device = [dev retain];
    b->rpd_scratch = [[MTL4RenderPassDescriptor alloc] init];
    b->queue = [dev newMTL4CommandQueue];
    if (!b->queue) {
      [b->device release];
      free(b);
      return STATUS_SUCCESS;
    }
    b->slot_count = (params->max_inflight >= 2 && params->max_inflight <= WMT4_MAX_SLOTS) ? params->max_inflight : WMT4_MAX_SLOTS;
    if (params->residency_set) {
      b->external_rs = [(id<MTLResidencySet>)params->residency_set retain];
      [b->queue addResidencySet:b->external_rs];
    }
    const char *drs_env = getenv("DXMT_M4_DEBUG_RS");
    b->debug_rs = (drs_env && strcmp(drs_env, "1") == 0);
    if (b->debug_rs) {
      MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
      rsd.label = @"MaltDXMT4FallbackRS";
      rsd.initialCapacity = 512;
      NSError *err = nil;
      b->fallback_rs = [dev newResidencySetWithDescriptor:rsd error:&err];
      [rsd release];
      if (b->fallback_rs)
        [b->queue addResidencySet:b->fallback_rs];
    }

    MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
    atd.maxBufferBindCount = 31;
    atd.maxTextureBindCount = 128;
    atd.maxSamplerStateBindCount = 16;
    atd.initializeBindings = YES;

    for (uint32_t i = 0; i < b->slot_count; i++) {
      b->slots[i].allocator = [dev newCommandAllocator];
      b->slots[i].cmdbuf = [dev newCommandBuffer];
      b->slots[i].vs_table = [dev newArgumentTableWithDescriptor:atd error:nil];
      b->slots[i].fs_table = [dev newArgumentTableWithDescriptor:atd error:nil];
      b->slots[i].obj_table = [dev newArgumentTableWithDescriptor:atd error:nil];
      b->slots[i].mesh_table = [dev newArgumentTableWithDescriptor:atd error:nil];
      b->slots[i].cs_table = [dev newArgumentTableWithDescriptor:atd error:nil];
      b->slots[i].inline_buf = [dev newBufferWithLength:WMT4_INLINE_BUF_SIZE options:MTLResourceStorageModeShared];
      if (b->slots[i].inline_buf && b->external_rs)
        [b->external_rs addAllocation:b->slots[i].inline_buf];
      b->slots[i].sem = dispatch_semaphore_create(1);
      atomic_init(&b->slots[i].last_error, 0);
    }
    [atd release];
    if (b->external_rs)
      [b->external_rs commit];
    if (b->slot_count > 0 && b->slots[0].vs_table)
      wmt4_cache_table_imps(b, b->slots[0].vs_table);
    atomic_init(&b->gpu_ns_total, 0);
    atomic_init(&b->gpu_commit_count, 0);
    const char *env = getenv("DXMT_METAL4");
    b->trace = (env && strcmp(env, "trace") == 0);
    const char *penv = getenv("DXMT_M4_PARALLEL");
    b->parallel_enabled = (!penv || strcmp(penv, "0") != 0);
    const char *ptenv = getenv("DXMT_M4_PARALLEL_THRESHOLD");
    long ptv = (ptenv && ptenv[0]) ? strtol(ptenv, NULL, 10) : 0;
    b->parallel_threshold = (ptv >= 64) ? (uint32_t)ptv : WMT4_DEFAULT_PARALLEL_THRESHOLD;
    params->ret = (obj_handle_t)b;
  }
#endif
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMT4Backend_destroy(void *obj) {
  struct unixcall_generic_obj_noret *params = obj;
#if defined(MAC_OS_VERSION_26_0)
  if (@available(macOS 26.0, *)) {
    struct wmt4_backend *b = (struct wmt4_backend *)params->handle;
    if (!b)
      return STATUS_SUCCESS;
    int any_slot_timeout = 0;
    for (uint32_t i = 0; i < b->slot_count; i++) {
      if (b->slots[i].sem) {
        long waited = dispatch_semaphore_wait(b->slots[i].sem, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC));
        if (waited == 0) {
          /* Restore count to its initial value (1) before releasing, or libdispatch traps with SIGILL. */
          dispatch_semaphore_signal(b->slots[i].sem);
          dispatch_release(b->slots[i].sem);
          b->slots[i].sem = NULL;
        } else {
          any_slot_timeout = 1;
          fprintf(stderr, "[dxmt-m4] WARN: slot %u still in flight on destroy; skipping release to avoid UAF\n", i);
          fflush(stderr);
          continue;
        }
      }
      wmt4_slot_clear_temps(b, &b->slots[i]);
      free(b->slots[i].temp_bufs.items);
      if (b->slots[i].inline_buf && b->external_rs)
        [b->external_rs removeAllocation:b->slots[i].inline_buf];
      [b->slots[i].inline_buf release];
      [b->slots[i].cs_table release];
      [b->slots[i].mesh_table release];
      [b->slots[i].obj_table release];
      [b->slots[i].fs_table release];
      [b->slots[i].vs_table release];
      [b->slots[i].cmdbuf release];
      wmt4_free_workers(b, &b->slots[i]);
      [b->slots[i].rpd_local release];
      [b->slots[i].allocator release];
    }
    uint64_t gcnt = atomic_load_explicit(&b->gpu_commit_count, memory_order_relaxed);
    uint64_t gns = atomic_load_explicit(&b->gpu_ns_total, memory_order_relaxed);
    if (b->trace || gcnt > 0) {
      fprintf(stderr, "[dxmt-m4-gpu] commits=%llu avgGpuCommitMs=%.3f parallelPasses=%llu\n",
              (unsigned long long)gcnt, gcnt ? (double)gns / (double)gcnt / 1e6 : 0.0,
              (unsigned long long)b->parallel_pass_count);
      fflush(stderr);
    }
    if (any_slot_timeout)
      return STATUS_SUCCESS;
    free(b->rs_seen.keys);
    if (b->temp_rs) {
      [b->queue removeResidencySet:b->temp_rs];
      [b->temp_rs release];
    }
    if (b->drawable_rs) {
      [b->queue removeResidencySet:b->drawable_rs];
      [b->drawable_rs release];
    }
    for (uint32_t i = 0; i < b->drawable_seen_count; i++) {
      [b->drawable_seen[i].tex release];
      b->drawable_seen[i].tex = nil;
    }
    b->drawable_seen_count = 0;
    if (b->fallback_rs) {
      [b->queue removeResidencySet:b->fallback_rs];
      [b->fallback_rs release];
    }
    if (b->external_rs) {
      [b->external_rs commit];
      [b->queue removeResidencySet:b->external_rs];
      [b->external_rs release];
    }
    [b->queue release];
    [b->fx_compiler release];
    [b->rpd_scratch release];
    [b->device release];
    free(b);
  }
#endif
  return STATUS_SUCCESS;
}

static uint32_t
wmt4_submit_batch_core(
    obj_handle_t backend_handle, const struct WMTBatchPassDesc *passes, uint32_t count,
    const struct WMT4EventWait *waits, uint32_t wait_count,
    obj_handle_t signal_event, uint64_t signal_value,
    obj_handle_t completion_monitor, uint64_t completion_seq,
    obj_handle_t present_drawable, double present_after
) {
  uint32_t ret_status = 0;
#if defined(MAC_OS_VERSION_26_0)
  if (@available(macOS 26.0, *)) {
    struct wmt4_backend *b = (struct wmt4_backend *)backend_handle;
    if (!b || (count == 0 && !signal_event && !completion_monitor))
      return 0;

    @autoreleasepool {
      uint32_t si = (uint32_t)(b->submit_count % b->slot_count);
      struct wmt4_slot *slot = &b->slots[si];
      dispatch_semaphore_wait(slot->sem, DISPATCH_TIME_FOREVER);
      wmt4_slot_clear_temps(b, slot);
      uint64_t alloc_sz = [slot->allocator allocatedSize];
      if (alloc_sz > b->max_alloc_bytes)
        b->max_alloc_bytes = alloc_sz;
      for (uint32_t w = 0; w < wait_count; w++) {
        if (waits[w].event)
          [b->queue waitForEvent:(id<MTLEvent>)waits[w].event value:waits[w].value];
      }

      if (__builtin_expect(alloc_sz > WMT4_ALLOC_HIGH_WATER, 0)) {
        [slot->allocator release];
        slot->allocator = [b->device newCommandAllocator];
      } else {
        [slot->allocator reset];
      }
      wmt4_reset_worker_allocators(b, slot);
      [slot->cmdbuf beginCommandBufferWithAllocator:slot->allocator];
      int cb_has_work = 0;
      uint32_t par_workers_used = 0;

      id<MTL4ComputeCommandEncoder> open_ce = nil;
      int open_ce_is_compute = 0;

      for (uint32_t i = 0; i < count; i++) {
        const struct WMTBatchPassDesc *p = &passes[i];
        const obj_handle_t *w_pre = WMT_HOSTPTR(p->wait_fences_pre.ptr);
        const obj_handle_t *w_frag = WMT_HOSTPTR(p->wait_fences_frag.ptr);
        const obj_handle_t *u_pre = WMT_HOSTPTR(p->update_fences_pre.ptr);
        const obj_handle_t *u_frag = WMT_HOSTPTR(p->update_fences_frag.ptr);
        const struct wmtcmd_base *cmd_head = WMT_HOSTPTR(p->cmd_head.ptr);

        switch ((enum WMTBatchPassType)p->type) {
        case WMTBatchPassRender: {
          if (open_ce) { [open_ce endEncoding]; open_ce = nil; }
          const struct WMTRenderPassInfo *rinfo = WMT_HOSTPTR(p->render_pass_info.ptr);
          if (!rinfo) break;
          for (unsigned c = 0; c < 8; c++) {
            if (rinfo->colors[c].texture && !(c == 0 && (p->flags & WMTBatchFlagDstNoResidency)))
              wmt4_rs_ensure(b, (id<MTLTexture>)rinfo->colors[c].texture);
            if (rinfo->colors[c].resolve_texture) wmt4_rs_ensure(b, (id<MTLTexture>)rinfo->colors[c].resolve_texture);
          }
          if (rinfo->depth.texture) wmt4_rs_ensure(b, (id<MTLTexture>)rinfo->depth.texture);
          if (rinfo->stencil.texture) wmt4_rs_ensure(b, (id<MTLTexture>)rinfo->stencil.texture);
          if (rinfo->visibility_buffer) wmt4_rs_ensure(b, (id<MTLBuffer>)rinfo->visibility_buffer);

          struct wmt4_render_state init_st;
          memset(&init_st, 0, sizeof(init_st));
          id<MTLBuffer> argbuf_p = (id<MTLBuffer>)p->argbuf;
          if (argbuf_p) {
            uint64_t ga = argbuf_p.gpuAddress;
            init_st.vbuf_mask = (1u << SM50_BINDING_INDEX_VERTEX_BUFFER) |
                                (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                                (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
            init_st.vbuf_base[SM50_BINDING_INDEX_VERTEX_BUFFER] = ga;
            init_st.vbuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER] = ga;
            init_st.vbuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE] = ga;
            if (p->flags & WMTBatchFlagHasSO) {
              init_st.vbuf_mask |= (1u << SM50_BINDING_INDEX_STREAM_OUTPUT0);
              init_st.vbuf_base[SM50_BINDING_INDEX_STREAM_OUTPUT0] = ga;
            }
            init_st.fbuf_mask = (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                                (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
            init_st.fbuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER] = ga;
            init_st.fbuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE] = ga;
          }
          const struct wmtcmd_base *seg_start[4] = {0};
          const struct wmtcmd_base *seg_stop[4] = {0};
          struct wmt4_render_state seg_state[4];
          uint32_t seg_count = wmt4_plan_parallel_render(b, p, rinfo, cmd_head, init_st, seg_start, seg_stop, seg_state);
          if (seg_count >= 2 && par_workers_used + seg_count <= WMT4_MAX_WORKERS) {
            int ok_workers = 1;
            struct wmt4_slot *seg_slots[4];
            for (uint32_t s = 0; s < seg_count; s++) {
              seg_slots[s] = wmt4_ensure_worker(b, slot, par_workers_used + s);
              if (!seg_slots[s]) { ok_workers = 0; break; }
            }
            if (ok_workers) {
              par_workers_used += seg_count;
              /* Flush any prior serial work before committing the stitched render pass. */
              if (cb_has_work) {
                [slot->cmdbuf endCommandBuffer];
                id<MTL4CommandBuffer> prev_cb = slot->cmdbuf;
                [b->queue commit:&prev_cb count:1];
                [slot->cmdbuf beginCommandBufferWithAllocator:slot->allocator];
                cb_has_work = 0;
              }
              uint64_t seg_skips[4] = {0, 0, 0, 0};
              dispatch_group_t grp = dispatch_group_create();
              dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
              for (uint32_t s = 1; s < seg_count; s++) {
                struct wmt4_slot *ws = seg_slots[s];
                struct wmt4_render_state sst_init = seg_state[s];
                const struct wmtcmd_base *sb = seg_start[s];
                const struct wmtcmd_base *se = seg_stop[s];
                MTL4RenderEncoderOptions eopt = (s + 1 == seg_count)
                    ? MTL4RenderEncoderOptionResuming
                    : (MTL4RenderEncoderOptionSuspending | MTL4RenderEncoderOptionResuming);
                uint64_t *sk = &seg_skips[s];
                dispatch_group_async(grp, dq, ^{
                  @autoreleasepool {
                    struct wmt4_render_state sst = sst_init;
                    [ws->cmdbuf beginCommandBufferWithAllocator:ws->allocator];
                    MTL4RenderPassDescriptor *rpd = wmt4_fill_rpd_target(
                        ws->rpd_local, &ws->rpd_color_mask, &ws->rpd_has_depth, &ws->rpd_has_stencil, rinfo, 0, 0
                    );
                    id<MTL4RenderCommandEncoder> we = [ws->cmdbuf renderCommandEncoderWithDescriptor:rpd options:eopt];
                    wmt4_populate_tables_from_state(b, ws, &sst);
                    wmt4_replay_render_state(b, ws, we, &sst);
                    wmt4_encode_render_commands_range(b, ws, rinfo, &we, sb, se, &sst, 0, sk);
                    if (s + 1 == seg_count) {
                      for (uint32_t f = 0; f < p->update_fences_frag_count; f++)
                        [we updateFence:(id<MTLFence>)u_frag[f] afterEncoderStages:MTLStageFragment];
                      for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
                        [we updateFence:(id<MTLFence>)u_pre[f]
                      afterEncoderStages:(MTLStageVertex | MTLStageObject | MTLStageMesh)];
                    }
                    [we endEncoding];
                    [ws->cmdbuf endCommandBuffer];
                  }
                });
              }
              struct wmt4_slot *w0 = seg_slots[0];
              struct wmt4_render_state st0 = seg_state[0];
              [w0->cmdbuf beginCommandBufferWithAllocator:w0->allocator];
              MTL4RenderPassDescriptor *rpd0 = wmt4_fill_rpd_target(
                  w0->rpd_local, &w0->rpd_color_mask, &w0->rpd_has_depth, &w0->rpd_has_stencil, rinfo, 0, 0
              );
              id<MTL4RenderCommandEncoder> e0 = [w0->cmdbuf renderCommandEncoderWithDescriptor:rpd0 options:MTL4RenderEncoderOptionSuspending];
              for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
                [e0 waitForFence:(id<MTLFence>)w_pre[f]
             beforeEncoderStages:(MTLStageVertex | MTLStageObject | MTLStageMesh)];
              for (uint32_t f = 0; f < p->wait_fences_frag_count; f++)
                [e0 waitForFence:(id<MTLFence>)w_frag[f] beforeEncoderStages:MTLStageFragment];
              wmt4_populate_tables_from_state(b, w0, &st0);
              wmt4_replay_render_state(b, w0, e0, &st0);
              wmt4_encode_render_commands_range(b, w0, rinfo, &e0, seg_start[0], seg_stop[0], &st0, 0, &seg_skips[0]);
              [e0 endEncoding];
              [w0->cmdbuf endCommandBuffer];

              dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
              dispatch_release(grp);

              id<MTL4CommandBuffer> cbs[4];
              for (uint32_t s = 0; s < seg_count; s++) {
                cbs[s] = seg_slots[s]->cmdbuf;
                b->state_skip_count += seg_skips[s];
              }
              [b->queue commit:cbs count:seg_count];
              b->parallel_pass_count++;
              break;
            }
          }

          cb_has_work = 1;
          uint32_t splits = count_render_splits(cmd_head);
          MTL4RenderPassDescriptor *desc = wmt4_fill_render_pass_descriptor(b, rinfo, 0, splits > 0 ? 1 : 0);
          id<MTL4RenderCommandEncoder> enc = [slot->cmdbuf renderCommandEncoderWithDescriptor:desc];
          wmt4_cache_renc_imps(b, enc);
          for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
            [enc waitForFence:(id<MTLFence>)w_pre[f]
          beforeEncoderStages:(MTLStageVertex | MTLStageObject | MTLStageMesh)];
          for (uint32_t f = 0; f < p->wait_fences_frag_count; f++)
            [enc waitForFence:(id<MTLFence>)w_frag[f] beforeEncoderStages:MTLStageFragment];

          struct wmt4_render_state st;
          memset(&st, 0, sizeof(st));
          id<MTLBuffer> argbuf = (id<MTLBuffer>)p->argbuf;
          if (argbuf) {
            wmt4_rs_ensure(b, argbuf);
            uint64_t ga = argbuf.gpuAddress;
            [slot->vs_table setAddress:ga atIndex:SM50_BINDING_INDEX_VERTEX_BUFFER];
            [slot->vs_table setAddress:ga atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
            [slot->vs_table setAddress:ga atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
            st.vbuf_mask |= (1u << SM50_BINDING_INDEX_VERTEX_BUFFER) |
                            (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                            (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
            st.vbuf_base[SM50_BINDING_INDEX_VERTEX_BUFFER] = ga;
            st.vbuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER] = ga;
            st.vbuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE] = ga;
            if (p->flags & WMTBatchFlagHasSO) {
              [slot->vs_table setAddress:ga atIndex:SM50_BINDING_INDEX_STREAM_OUTPUT0];
              st.vbuf_mask |= (1u << SM50_BINDING_INDEX_STREAM_OUTPUT0);
              st.vbuf_base[SM50_BINDING_INDEX_STREAM_OUTPUT0] = ga;
            }
            [slot->fs_table setAddress:ga atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
            [slot->fs_table setAddress:ga atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
            st.fbuf_mask |= (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                            (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
            st.fbuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER] = ga;
            st.fbuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE] = ga;
            st.dirty_stages |= MTLRenderStageVertex | MTLRenderStageFragment;
            if (p->flags & (WMTBatchFlagHasGeom | WMTBatchFlagHasTess)) {
              [slot->obj_table setAddress:ga atIndex:SM50_BINDING_INDEX_VERTEX_BUFFER];
              [slot->obj_table setAddress:ga atIndex:SM50_BINDING_INDEX_DRAW_ARGUMENTS];
              [slot->obj_table setAddress:ga atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
              [slot->obj_table setAddress:ga atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
              st.obuf_mask |= (1u << SM50_BINDING_INDEX_VERTEX_BUFFER) |
                              (1u << SM50_BINDING_INDEX_DRAW_ARGUMENTS) |
                              (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                              (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
              st.obuf_base[SM50_BINDING_INDEX_VERTEX_BUFFER] = ga;
              st.obuf_base[SM50_BINDING_INDEX_DRAW_ARGUMENTS] = ga;
              st.obuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER] = ga;
              st.obuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE] = ga;
              if (p->flags & WMTBatchFlagHasTess) {
                [slot->obj_table setAddress:ga atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER2];
                [slot->obj_table setAddress:ga atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE2];
                st.obuf_mask |= (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER2) |
                                (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE2);
                st.obuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER2] = ga;
                st.obuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE2] = ga;
              }
              [slot->mesh_table setAddress:ga atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
              [slot->mesh_table setAddress:ga atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
              st.mbuf_mask |= (1u << SM50_BINDING_INDEX_CONSTANT_BUFFER) |
                              (1u << SM50_BINDING_INDEX_ARGUMENT_TABLE);
              st.mbuf_base[SM50_BINDING_INDEX_CONSTANT_BUFFER] = ga;
              st.mbuf_base[SM50_BINDING_INDEX_ARGUMENT_TABLE] = ga;
              st.dirty_stages |= MTLRenderStageObject | MTLRenderStageMesh;
            }
          }
          if (cmd_head)
            wmt4_encode_render_commands(b, slot, rinfo, &enc, cmd_head, &st, splits);
          for (uint32_t f = 0; f < p->update_fences_frag_count; f++)
            [enc updateFence:(id<MTLFence>)u_frag[f] afterEncoderStages:MTLStageFragment];
          for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
            [enc updateFence:(id<MTLFence>)u_pre[f]
          afterEncoderStages:(MTLStageVertex | MTLStageObject | MTLStageMesh)];
          [enc endEncoding];
          break;
        }
        case WMTBatchPassCompute: {
          cb_has_work = 1;
          int has_wf = (p->wait_fences_pre_count > 0);
          int has_uf = (p->update_fences_pre_count > 0);
          if (open_ce && !has_wf) {
            MTLStages prev_s = open_ce_is_compute ? MTLStageDispatch : MTLStageBlit;
            [open_ce barrierAfterEncoderStages:prev_s beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
          } else {
            if (open_ce) [open_ce endEncoding];
            open_ce = [slot->cmdbuf computeCommandEncoder];
            for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
              [open_ce waitForFence:(id<MTLFence>)w_pre[f] beforeEncoderStages:MTLStageDispatch];
          }
          open_ce_is_compute = 1;
          uint64_t cs_argbuf_ga = 0;
          if (p->argbuf) {
            id<MTLBuffer> ab = (id<MTLBuffer>)p->argbuf;
            wmt4_rs_ensure(b, ab);
            cs_argbuf_ga = ab.gpuAddress;
            [slot->cs_table setAddress:cs_argbuf_ga atIndex:SM50_BINDING_INDEX_CONSTANT_BUFFER];
            [slot->cs_table setAddress:cs_argbuf_ga atIndex:SM50_BINDING_INDEX_ARGUMENT_TABLE];
            [open_ce setArgumentTable:slot->cs_table];
          }
          if (cmd_head)
            wmt4_encode_compute_commands(b, slot, open_ce, cmd_head, cs_argbuf_ga);
          if (has_uf) {
            for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
              [open_ce updateFence:(id<MTLFence>)u_pre[f] afterEncoderStages:MTLStageDispatch];
            [open_ce endEncoding];
            open_ce = nil;
          }
          break;
        }
        case WMTBatchPassBlit: {
          cb_has_work = 1;
          int has_wf = (p->wait_fences_pre_count > 0);
          int has_uf = (p->update_fences_pre_count > 0);
          if (open_ce && !has_wf) {
            MTLStages prev_s = open_ce_is_compute ? MTLStageDispatch : MTLStageBlit;
            [open_ce barrierAfterEncoderStages:prev_s beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
          } else {
            if (open_ce) [open_ce endEncoding];
            open_ce = [slot->cmdbuf computeCommandEncoder];
            for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
              [open_ce waitForFence:(id<MTLFence>)w_pre[f] beforeEncoderStages:MTLStageBlit];
          }
          open_ce_is_compute = 0;
          if (cmd_head)
            wmt4_encode_blit_commands(b, open_ce, cmd_head, (p->flags & WMTBatchFlagDstNoResidency) ? 1 : 0);
          if (has_uf) {
            for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
              [open_ce updateFence:(id<MTLFence>)u_pre[f] afterEncoderStages:MTLStageBlit];
            [open_ce endEncoding];
            open_ce = nil;
          }
          break;
        }
        case WMTBatchPassSignalEvent:
          if (open_ce) { [open_ce endEncoding]; open_ce = nil; }
          if (cb_has_work) {
            [slot->cmdbuf endCommandBuffer];
            if (b->fallback_rs_dirty && b->fallback_rs) { [b->fallback_rs commit]; b->fallback_rs_dirty = 0; }
            id<MTL4CommandBuffer> mid_cb = slot->cmdbuf;
            [b->queue commit:&mid_cb count:1];
            [slot->cmdbuf beginCommandBufferWithAllocator:slot->allocator];
            cb_has_work = 0;
          }
          [b->queue signalEvent:(id<MTLEvent>)p->event value:p->event_value];
          break;
        case WMTBatchPassWaitEvent:
          if (open_ce) { [open_ce endEncoding]; open_ce = nil; }
          if (cb_has_work) {
            [slot->cmdbuf endCommandBuffer];
            if (b->fallback_rs_dirty && b->fallback_rs) { [b->fallback_rs commit]; b->fallback_rs_dirty = 0; }
            id<MTL4CommandBuffer> mid_cb = slot->cmdbuf;
            [b->queue commit:&mid_cb count:1];
            [slot->cmdbuf beginCommandBufferWithAllocator:slot->allocator];
            cb_has_work = 0;
          }
          [b->queue waitForEvent:(id<MTLEvent>)p->event value:p->event_value];
          break;
        case WMTBatchPassTimestamp:
          if (open_ce) { [open_ce endEncoding]; open_ce = nil; }
          if (p->event) {
            [slot->cmdbuf writeTimestampIntoHeap:(id<MTL4CounterHeap>)p->event atIndex:(NSUInteger)p->event_value];
            cb_has_work = 1;
          }
          break;
        case WMTBatchPassSpatialScale: {
          const struct wmt4_spatial_scale_cmd *sc = (const struct wmt4_spatial_scale_cmd *)cmd_head;
          if (sc && sc->scaler && sc->color && sc->output) {
            cb_has_work = 1;
            if (open_ce) { [open_ce endEncoding]; open_ce = nil; }
            id<MTL4FXSpatialScaler> scaler = (id<MTL4FXSpatialScaler>)sc->scaler;
            id<MTLTexture> color = (id<MTLTexture>)sc->color;
            id<MTLTexture> output = (id<MTLTexture>)sc->output;
            wmt4_rs_ensure(b, color);
            wmt4_rs_ensure(b, output);
            {
              id<MTL4ComputeCommandEncoder> be = [slot->cmdbuf computeCommandEncoder];
              for (uint32_t f = 0; f < p->wait_fences_pre_count; f++)
                [be waitForFence:(id<MTLFence>)w_pre[f] beforeEncoderStages:MTLStageBlit];
              [be barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
              [be endEncoding];
            }
            scaler.colorTexture = color;
            scaler.outputTexture = output;
            scaler.fence = nil;
            [scaler encodeToCommandBuffer:slot->cmdbuf];
            {
              id<MTL4ComputeCommandEncoder> ee = [slot->cmdbuf computeCommandEncoder];
              [ee barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll visibilityOptions:MTL4VisibilityOptionDevice];
              for (uint32_t f = 0; f < p->update_fences_pre_count; f++)
                [ee updateFence:(id<MTLFence>)u_pre[f] afterEncoderStages:MTLStageBlit];
              [ee endEncoding];
            }
          }
          break;
        }
        }
      }
      if (open_ce) { [open_ce endEncoding]; open_ce = nil; }
      [slot->cmdbuf endCommandBuffer];

      if (b->temp_rs_dirty && b->temp_rs) {
        [b->temp_rs commit];
        b->temp_rs_dirty = 0;
      }
      if (b->fallback_rs_dirty && b->fallback_rs) {
        [b->fallback_rs commit];
        b->fallback_rs_dirty = 0;
      }

      if (present_drawable) {
        id<MTLTexture> dtex = [(id<MTLDrawable>)present_drawable respondsToSelector:@selector(texture)]
                                  ? [(id<CAMetalDrawable>)present_drawable texture]
                                  : nil;
        if (dtex) {
          int found = -1;
          for (uint32_t di = 0; di < b->drawable_seen_count; di++) {
            if (b->drawable_seen[di].tex == dtex) {
              b->drawable_seen[di].last_submit = b->submit_count + 1;
              found = (int)di;
              break;
            }
          }
          if (found < 0) {
            if (!b->drawable_rs) {
              MTLResidencySetDescriptor *drsd = [[MTLResidencySetDescriptor alloc] init];
              drsd.label = @"MaltDXMT4DrawableRS";
              drsd.initialCapacity = 16;
              NSError *derr = nil;
              b->drawable_rs = [b->device newResidencySetWithDescriptor:drsd error:&derr];
              [drsd release];
              if (b->drawable_rs)
                [b->queue addResidencySet:b->drawable_rs];
            }
            if (b->drawable_rs) {
              if (b->drawable_seen_count >= 16) {
                uint32_t evict = 0;
                for (uint32_t di = 1; di < b->drawable_seen_count; di++) {
                  if (b->drawable_seen[di].last_submit < b->drawable_seen[evict].last_submit)
                    evict = di;
                }
                if (b->submit_count + 1 >= b->drawable_seen[evict].last_submit + b->slot_count) {
                  [b->drawable_rs removeAllocation:b->drawable_seen[evict].tex];
                  [b->drawable_seen[evict].tex release];
                  b->drawable_seen[evict].tex = [dtex retain];
                  b->drawable_seen[evict].last_submit = b->submit_count + 1;
                  [b->drawable_rs addAllocation:dtex];
                  [b->drawable_rs commit];
                }
              } else {
                b->drawable_seen[b->drawable_seen_count].tex = [dtex retain];
                b->drawable_seen[b->drawable_seen_count].last_submit = b->submit_count + 1;
                b->drawable_seen_count++;
                [b->drawable_rs addAllocation:dtex];
                [b->drawable_rs commit];
              }
            }
          }
        }
        [b->queue waitForDrawable:(id<MTLDrawable>)present_drawable];
      }

      malt_completion_monitor_t *mon = (malt_completion_monitor_t *)completion_monitor;
      if (mon)
        malt_completion_monitor_retain(mon);
      dispatch_semaphore_t sem = slot->sem;
      _Atomic uint32_t *err_slot = &slot->last_error;
      _Atomic uint64_t *gpu_ns_ptr = &b->gpu_ns_total;
      _Atomic uint64_t *gpu_cnt_ptr = &b->gpu_commit_count;
      MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
      [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        uint32_t st = fb.error ? (uint32_t)MTLCommandBufferStatusError : (uint32_t)MTLCommandBufferStatusCompleted;
        if (fb.error) {
          atomic_store_explicit(err_slot, 1u, memory_order_release);
          fprintf(stderr, "[dxmt-m4] GPU commit error: %s\n", fb.error.localizedDescription.UTF8String);
          fflush(stderr);
        } else if (fb.GPUEndTime > fb.GPUStartTime) {
          uint64_t ns = (uint64_t)((fb.GPUEndTime - fb.GPUStartTime) * 1e9);
          atomic_fetch_add_explicit(gpu_ns_ptr, ns, memory_order_relaxed);
          atomic_fetch_add_explicit(gpu_cnt_ptr, 1, memory_order_relaxed);
        }
        if (mon) {
          malt_completion_monitor_push(mon, completion_seq, fb.GPUStartTime, fb.GPUEndTime, st);
          malt_completion_monitor_release(mon);
        }
        dispatch_semaphore_signal(sem);
      }];
      id<MTL4CommandBuffer> cb = slot->cmdbuf;
      [b->queue commit:&cb count:1 options:opts];
      [opts release];
      if (present_drawable) {
        [b->queue signalDrawable:(id<MTLDrawable>)present_drawable];
        malt_attach_scanout_probe((id<MTLDrawable>)present_drawable);
        if (present_after > 0.0)
          [(id<MTLDrawable>)present_drawable presentAfterMinimumDuration:present_after];
        else
          [(id<MTLDrawable>)present_drawable present];
        if (b->rpd_color_mask & 1u) {
          b->rpd_scratch.colorAttachments[0].texture = nil;
          b->rpd_scratch.colorAttachments[0].resolveTexture = nil;
          b->rpd_color_mask &= (uint8_t)~1u;
        }
      }
      if (signal_event)
        [b->queue signalEvent:(id<MTLEvent>)signal_event value:signal_value];

      b->submit_count++;
      b->pass_count += count;
      ret_status = atomic_exchange_explicit(&slot->last_error, 0u, memory_order_acquire);
    }
  }
#endif
  return ret_status;
}

static NTSTATUS
_WMT4Backend_submitBatch(void *obj) {
  struct unixcall_wmt4_submit_batch *params = obj;
  params->ret_status = wmt4_submit_batch_core(
      params->backend, WMT_HOSTPTR(params->passes.ptr), params->pass_count,
      WMT_HOSTPTR(params->waits.ptr), params->wait_count,
      params->signal_event, params->signal_value, NULL_OBJECT_HANDLE, 0,
      NULL_OBJECT_HANDLE, 0.0
  );
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMT4Backend_submitBatchEx(void *obj) {
  struct unixcall_wmt4_submit_batch_ex *params = obj;
  params->ret_status = wmt4_submit_batch_core(
      params->backend, WMT_HOSTPTR(params->passes.ptr), params->pass_count,
      WMT_HOSTPTR(params->waits.ptr), params->wait_count,
      params->signal_event, params->signal_value,
      params->completion_monitor, params->completion_seq,
      NULL_OBJECT_HANDLE, 0.0
  );
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMT4Backend_getInfo(void *obj) {
  struct unixcall_wmt4_get_info *params = obj;
  struct WMT4BackendInfo *info = WMT_HOSTPTR(params->info.ptr);
  if (!info)
    return STATUS_SUCCESS;
  memset(info, 0, sizeof(*info));
#if defined(MAC_OS_VERSION_26_0)
  if (@available(macOS 26.0, *)) {
    info->supported = 1;
    struct wmt4_backend *b = (struct wmt4_backend *)params->backend;
    if (b) {
      info->active = 1;
      info->submit_count = b->submit_count;
      info->pass_count = b->pass_count;
      info->split_count = b->split_count;
      info->state_skip_count = b->state_skip_count;
      info->fallback_residency_adds = b->fallback_rs_adds;
      info->max_allocator_bytes = b->max_alloc_bytes;
      info->gpu_ns_total = atomic_load_explicit(&b->gpu_ns_total, memory_order_relaxed);
      info->gpu_commit_count = atomic_load_explicit(&b->gpu_commit_count, memory_order_relaxed);
    }
  }
#endif
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMT4Backend_createCounterHeap(void *obj) {
  struct unixcall_wmt4_create_counter_heap *params = obj;
  params->ret = NULL_OBJECT_HANDLE;
#if defined(MAC_OS_VERSION_26_0)
  if (@available(macOS 26.0, *)) {
    struct wmt4_backend *b = (struct wmt4_backend *)params->backend;
    if (!b || !b->device || params->count == 0)
      return STATUS_SUCCESS;
    MTL4CounterHeapDescriptor *hd = [[MTL4CounterHeapDescriptor alloc] init];
    hd.type = MTL4CounterHeapTypeTimestamp;
    hd.count = params->count;
    NSError *err = nil;
    id<MTL4CounterHeap> heap = [b->device newCounterHeapWithDescriptor:hd error:&err];
    [hd release];
    if (heap) {
      [heap invalidateCounterRange:NSMakeRange(0, params->count)];
      params->ret = (obj_handle_t)heap;
    }
  }
#endif
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMT4CounterHeap_resolve(void *obj) {
  struct unixcall_wmt4_resolve_counter_heap *params = obj;
  params->ret_ok = 0;
#if defined(MAC_OS_VERSION_26_0)
  if (@available(macOS 26.0, *)) {
    id<MTLDevice> dev = (id<MTLDevice>)params->device;
    id<MTL4CounterHeap> heap = (id<MTL4CounterHeap>)params->heap;
    uint64_t *out_ns = WMT_HOSTPTR(params->out_ns.ptr);
    if (!dev || !heap || !out_ns || params->count == 0)
      return STATUS_SUCCESS;
    if ((uint64_t)params->start + params->count > heap.count)
      return STATUS_SUCCESS;
    @autoreleasepool {
      NSData *data = [heap resolveCounterRange:NSMakeRange(params->start, params->count)];
      if (data && data.length >= (NSUInteger)params->count * sizeof(uint64_t)) {
        const uint64_t *raw = (const uint64_t *)data.bytes;
        uint64_t freq = [dev queryTimestampFrequency];
        if (freq == 0)
          freq = 1000000000ull;
        for (uint32_t i = 0; i < params->count; i++) {
          out_ns[i] = (freq == 1000000000ull)
                          ? raw[i]
                          : (uint64_t)((__uint128_t)raw[i] * 1000000000ull / freq);
        }
        params->ret_ok = 1;
      }
    }
  }
#endif
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMT4Backend_newSpatialScaler(void *obj) {
  struct unixcall_wmt4_new_spatial_scaler *params = obj;
  params->ret = NULL_OBJECT_HANDLE;
#if defined(MAC_OS_VERSION_26_0)
  if (@available(macOS 26.0, *)) {
    struct wmt4_backend *b = (struct wmt4_backend *)params->backend;
    const struct WMTFXSpatialScalerInfo *info = WMT_HOSTPTR(params->info.ptr);
    if (!b || !b->device || !info || ![MTLFXSpatialScalerDescriptor supportsMetal4FX:b->device])
      return STATUS_SUCCESS;
    id<MTL4Compiler> comp = fw_dxmt_m4c.spec_compiler;
    if (!comp) {
      if (!b->fx_compiler) {
        MTL4CompilerDescriptor *cd = [[MTL4CompilerDescriptor alloc] init];
        NSError *cerr = nil;
        b->fx_compiler = [b->device newCompilerWithDescriptor:cd error:&cerr];
        [cd release];
      }
      comp = b->fx_compiler;
    }
    if (!comp)
      return STATUS_SUCCESS;
    MTLFXSpatialScalerDescriptor *desc = [[MTLFXSpatialScalerDescriptor alloc] init];
    desc.colorTextureFormat = to_metal_pixel_format(info->color_format);
    desc.outputTextureFormat = to_metal_pixel_format(info->output_format);
    desc.inputWidth = info->input_width;
    desc.inputHeight = info->input_height;
    desc.outputWidth = info->output_width;
    desc.outputHeight = info->output_height;
    if (desc.colorTextureFormat == MTLPixelFormatRGBA16Float ||
        desc.colorTextureFormat == MTLPixelFormatRGBA32Float ||
        desc.colorTextureFormat == MTLPixelFormatRG11B10Float)
      desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
    params->ret = (obj_handle_t)[desc newSpatialScalerWithDevice:b->device compiler:comp];
    [desc release];
  }
#endif
  return STATUS_SUCCESS;
}

static NTSTATUS
_WMT4Backend_submitBatchPresent(void *obj) {
  struct unixcall_wmt4_submit_batch_present *params = obj;
  params->ret_status = wmt4_submit_batch_core(
      params->backend, WMT_HOSTPTR(params->passes.ptr), params->pass_count,
      WMT_HOSTPTR(params->waits.ptr), params->wait_count,
      params->signal_event, params->signal_value,
      params->completion_monitor, params->completion_seq,
      params->drawable, params->after_duration
  );
  return STATUS_SUCCESS;
}

const void *__wine_unix_call_funcs[] = {
    &_NSObject_retain,
    &_NSObject_release,
    &_NSArray_object,
    &_NSArray_count,
    &_MTLCopyAllDevices,
    &_MTLDevice_recommendedMaxWorkingSetSize,
    &_MTLDevice_currentAllocatedSize,
    &_MTLDevice_name,
    &_NSString_getCString,
    &_MTLDevice_newCommandQueue,
    &_NSAutoreleasePool_alloc_init,
    &_MTLCommandQueue_commandBuffer,
    &_MTLCommandBuffer_commit,
    &_MTLCommandBuffer_waitUntilCompleted,
    &_MTLCommandBuffer_status,
    &_MTLDevice_newSharedEvent,
    &_MTLSharedEvent_signaledValue,
    &_MTLCommandBuffer_encodeSignalEvent,
    &_MTLDevice_newBuffer,
    &_MTLDevice_newSamplerState,
    &_MTLDevice_newDepthStencilState,
    &_MTLDevice_newTexture,
    &_MTLBuffer_newTexture,
    &_MTLTexture_newTextureView,
    &_MTLDevice_minimumLinearTextureAlignmentForPixelFormat,
    &_MTLDevice_newLibrary,
    &_MTLLibrary_newFunction,
    &_NSString_lengthOfBytesUsingEncoding,
    &_NSObject_description,
    &_MTLDevice_newComputePipelineState,
    &_MTLCommandBuffer_blitCommandEncoder,
    &_MTLCommandBuffer_computeCommandEncoder,
    &_MTLCommandBuffer_renderCommandEncoder,
    &_MTLCommandEncoder_endEncoding,
    &_MTLDevice_newRenderPipelineState,
    &_MTLDevice_newMeshRenderPipelineState,
    &_MTLBlitCommandEncoder_encodeCommands,
    &_MTLComputeCommandEncoder_encodeCommands,
    &_MTLRenderCommandEncoder_encodeCommands,
    &_MTLTexture_pixelFormat,
    &_MTLTexture_width,
    &_MTLTexture_height,
    &_MTLTexture_depth,
    &_MTLTexture_arrayLength,
    &_MTLTexture_mipmapLevelCount,
    &_MTLTexture_replaceRegion,
    &_MTLBuffer_didModifyRange,
    &_MTLCommandBuffer_presentDrawable,
    &_MTLCommandBuffer_presentDrawableAfterMinimumDuration,
    &_MTLDevice_supportsFamily,
    &_MTLDevice_supportsBCTextureCompression,
    &_MTLDevice_supportsTextureSampleCount,
    &_MTLDevice_hasUnifiedMemory,
    &_MTLCaptureManager_sharedCaptureManager,
    &_MTLCaptureManager_startCapture,
    &_MTLCaptureManager_stopCapture,
    &_MTLDevice_newTemporalScaler,
    &_MTLDevice_newSpatialScaler,
    &_MTLCommandBuffer_encodeTemporalScale,
    &_MTLCommandBuffer_encodeSpatialScale,
    &_NSString_string,
    &_NSString_alloc_init,
    &_DeveloperHUDProperties_instance,
    &_DeveloperHUDProperties_addLabel,
    &_DeveloperHUDProperties_updateLabel,
    &_DeveloperHUDProperties_remove,
    &_MetalDrawable_texture,
    &_MetalLayer_nextDrawable,
    &_MTLDevice_supportsFXSpatialScaler,
    &_MTLDevice_supportsFXTemporalScaler,
    &_MetalLayer_setProps,
    &_MetalLayer_getProps,
    &_CreateMetalViewFromHWND,
    &_ReleaseMetalView,
    &thunk_SM50Initialize,
    &thunk_SM50Destroy,
    &thunk_SM50Compile,
    &thunk_SM50GetCompiledBitcode,
    &thunk_SM50DestroyBitcode,
    &thunk_SM50GetErrorMessage,
    &thunk_SM50FreeError,
    &thunk_SM50CompileGeometryPipelineVertex,
    &thunk_SM50CompileGeometryPipelineGeometry,
    NULL,
    &thunk_SM50CompileTessellationPipelineHull,
    &thunk_SM50CompileTessellationPipelineDomain,
    &_MTLCommandEncoder_setLabel,
    &_MTLDevice_setShouldMaximizeConcurrentCompilation,
    &thunk_SM50GetArgumentsInfo,
    &_MTLCommandBuffer_error,
    &_MTLCommandBuffer_logs,
    &_MTLLogContainer_enumerate,
    &_CGColorSpace_checkColorSpaceSupported,
    &_MetalLayer_setColorSpace,
    &_WMTGetPrimaryDisplayId,
    &_WMTGetSecondaryDisplayId,
    &_WMTGetDisplayDescription,
    &_MetalLayer_getEDRValue,
    &_MTLLibrary_newFunctionWithConstants,
    &_WMTQueryDisplaySetting,
    &_WMTUpdateDisplaySetting,
    &_WMTQueryDisplaySettingForLayer,
    &_MTLCommandBuffer_encodeWaitForEvent,
    &_MTLSharedEvent_signalValue,
    &_MTLSharedEvent_setWin32EventAtValue,
    &_MTLDevice_newFence,
    &_MTLDevice_newEvent,
    &_MTLBuffer_updateContents,
    &_SharedEventListener_create,
    &_SharedEventListener_start,
    &_SharedEventListener_destroy,
    &_WMTGetOSVersion,
    &_MTLDevice_newBinaryArchive,
    &_MTLBinaryArchive_serialize,
    &_DispatchData_alloc_init,
    &_CacheReader_alloc_init,
    &_CacheReader_get,
    &_CacheWriter_alloc_init,
    &_CacheWriter_set,
    &_WMTSetMetalShaderCachePath,
    &_MTLDevice_newSharedTexture,
    &_WMTBootstrapRegister,
    &_WMTBootstrapLookUp,
    &_MTLSharedEvent_createMachPort,
    &_MTLDevice_newSharedEventWithMachPort,
    &_MTLDevice_registryID,
    &_MTLSharedEvent_waitUntilSignaledValue,
    &_MTLCounterSampleBuffer_newTimestampBuffer,
    &_MTLCounterSampleBuffer_resolveCounterRange,
    &_MTLCommandBuffer_blitCommandEncoderWithSampleBuffers,
    &_MTLCommandBuffer_property,
    &_MTLDevice_newTileRenderPipelineState,
    &_MTLDevice_newResidencySet,
    &_MTLResidencySet_addAllocations,
    &_MTLResidencySet_removeAllocations,
    &_MTLResidencySet_removeAllAllocations,
    &_MTLResidencySet_commit,
    &_MTLCommandQueue_addResidencySet,
    &_MTLDevice_newHeap,
    &_MTLDevice_heapBufferSizeAndAlign,
    &_MTLDevice_heapTextureSizeAndAlign,
    &_MTLHeap_newBuffer,
    &_MTLHeap_newTexture,
    &_MTLDevice_newIndirectCommandBuffer,
    &_MTLDevice_newLibraryWithSource,
    &_MTLTexture_getBytes,
    &_WMTSetShaderCompileThread,
    &_MetalLayer_getPresentStats,
    &_WMTCompletionMonitor_create,
    &_WMTCompletionMonitor_destroy,
    &_MTLCommandBuffer_addCompletionMonitor,
    &_WMTCompletionMonitor_wait,
    &_MTLResidencySet_create,
    &_MTLResidencySet_destroy,
    &_MTLResidencySet_updateBatch,
    &_MTLCommandBuffer_encodeBatch,
    &_WMT4Backend_create,
    &_WMT4Backend_destroy,
    &_WMT4Backend_submitBatch,
    &_WMT4Backend_getInfo,
    &_WMT4Backend_submitBatchEx,
    &_WMT4Backend_createCounterHeap,
    &_WMT4CounterHeap_resolve,
    &_WMT4Backend_newSpatialScaler,
    &_WMT4Backend_submitBatchPresent,
};

#ifndef DXMT_NATIVE
const void *__wine_unix_call_wow64_funcs[] = {
    &_NSObject_retain,
    &_NSObject_release,
    &_NSArray_object,
    &_NSArray_count,
    &_MTLCopyAllDevices,
    &_MTLDevice_recommendedMaxWorkingSetSize,
    &_MTLDevice_currentAllocatedSize,
    &_MTLDevice_name,
    &_NSString_getCString,
    &_MTLDevice_newCommandQueue,
    &_NSAutoreleasePool_alloc_init,
    &_MTLCommandQueue_commandBuffer,
    &_MTLCommandBuffer_commit,
    &_MTLCommandBuffer_waitUntilCompleted,
    &_MTLCommandBuffer_status,
    &_MTLDevice_newSharedEvent,
    &_MTLSharedEvent_signaledValue,
    &_MTLCommandBuffer_encodeSignalEvent,
    &_MTLDevice_newBuffer,
    &_MTLDevice_newSamplerState,
    &_MTLDevice_newDepthStencilState,
    &_MTLDevice_newTexture,
    &_MTLBuffer_newTexture,
    &_MTLTexture_newTextureView,
    &_MTLDevice_minimumLinearTextureAlignmentForPixelFormat,
    &_MTLDevice_newLibrary,
    &_MTLLibrary_newFunction,
    &_NSString_lengthOfBytesUsingEncoding,
    &_NSObject_description,
    &_MTLDevice_newComputePipelineState,
    &_MTLCommandBuffer_blitCommandEncoder,
    &_MTLCommandBuffer_computeCommandEncoder,
    &_MTLCommandBuffer_renderCommandEncoder,
    &_MTLCommandEncoder_endEncoding,
    &_MTLDevice_newRenderPipelineState,
    &_MTLDevice_newMeshRenderPipelineState,
    &_MTLBlitCommandEncoder_encodeCommands,
    &_MTLComputeCommandEncoder_encodeCommands,
    &_MTLRenderCommandEncoder_encodeCommands,
    &_MTLTexture_pixelFormat,
    &_MTLTexture_width,
    &_MTLTexture_height,
    &_MTLTexture_depth,
    &_MTLTexture_arrayLength,
    &_MTLTexture_mipmapLevelCount,
    &_MTLTexture_replaceRegion,
    &_MTLBuffer_didModifyRange,
    &_MTLCommandBuffer_presentDrawable,
    &_MTLCommandBuffer_presentDrawableAfterMinimumDuration,
    &_MTLDevice_supportsFamily,
    &_MTLDevice_supportsBCTextureCompression,
    &_MTLDevice_supportsTextureSampleCount,
    &_MTLDevice_hasUnifiedMemory,
    &_MTLCaptureManager_sharedCaptureManager,
    &_MTLCaptureManager_startCapture,
    &_MTLCaptureManager_stopCapture,
    &_MTLDevice_newTemporalScaler,
    &_MTLDevice_newSpatialScaler,
    &_MTLCommandBuffer_encodeTemporalScale,
    &_MTLCommandBuffer_encodeSpatialScale,
    &_NSString_string,
    &_NSString_alloc_init,
    &_DeveloperHUDProperties_instance,
    &_DeveloperHUDProperties_addLabel,
    &_DeveloperHUDProperties_updateLabel,
    &_DeveloperHUDProperties_remove,
    &_MetalDrawable_texture,
    &_MetalLayer_nextDrawable,
    &_MTLDevice_supportsFXSpatialScaler,
    &_MTLDevice_supportsFXTemporalScaler,
    &_MetalLayer_setProps,
    &_MetalLayer_getProps,
    &_CreateMetalViewFromHWND,
    &_ReleaseMetalView,
    &thunk32_SM50Initialize,
    &thunk_SM50Destroy,
    &thunk32_SM50Compile,
    &thunk32_SM50GetCompiledBitcode,
    &thunk_SM50DestroyBitcode,
    &thunk32_SM50GetErrorMessage,
    &thunk_SM50FreeError,
    &thunk32_SM50CompileGeometryPipelineVertex,
    &thunk32_SM50CompileGeometryPipelineGeometry,
    NULL,
    &thunk32_SM50CompileTessellationPipelineHull,
    &thunk32_SM50CompileTessellationPipelineDomain,
    &_MTLCommandEncoder_setLabel,
    &_MTLDevice_setShouldMaximizeConcurrentCompilation,
    &thunk32_SM50GetArgumentsInfo,
    &_MTLCommandBuffer_error,
    &_MTLCommandBuffer_logs,
    &_MTLLogContainer_enumerate,
    &_CGColorSpace_checkColorSpaceSupported,
    &_MetalLayer_setColorSpace,
    &_WMTGetPrimaryDisplayId,
    &_WMTGetSecondaryDisplayId,
    &_WMTGetDisplayDescription,
    &_MetalLayer_getEDRValue,
    &_MTLLibrary_newFunctionWithConstants,
    &_WMTQueryDisplaySetting,
    &_WMTUpdateDisplaySetting,
    &_WMTQueryDisplaySettingForLayer,
    &_MTLCommandBuffer_encodeWaitForEvent,
    &_MTLSharedEvent_signalValue,
    &_MTLSharedEvent_setWin32EventAtValue,
    &_MTLDevice_newFence,
    &_MTLDevice_newEvent,
    &_MTLBuffer_updateContents,
    &_SharedEventListener_create,
    &_SharedEventListener_start,
    &_SharedEventListener_destroy,
    &_WMTGetOSVersion,
    &_MTLDevice_newBinaryArchive,
    &_MTLBinaryArchive_serialize,
    &_DispatchData_alloc_init,
    &_CacheReader_alloc_init,
    &_CacheReader_get,
    &_CacheWriter_alloc_init,
    &_CacheWriter_set,
    &_WMTSetMetalShaderCachePath,
    &_MTLDevice_newSharedTexture,
    &_WMTBootstrapRegister,
    &_WMTBootstrapLookUp,
    &_MTLSharedEvent_createMachPort,
    &_MTLDevice_newSharedEventWithMachPort,
    &_MTLDevice_registryID,
    &_MTLSharedEvent_waitUntilSignaledValue,
    &_MTLCounterSampleBuffer_newTimestampBuffer,
    &_MTLCounterSampleBuffer_resolveCounterRange,
    &_MTLCommandBuffer_blitCommandEncoderWithSampleBuffers,
    &_MTLCommandBuffer_property,
    &_MTLDevice_newTileRenderPipelineState,
    &_MTLDevice_newResidencySet,
    &_MTLResidencySet_addAllocations,
    &_MTLResidencySet_removeAllocations,
    &_MTLResidencySet_removeAllAllocations,
    &_MTLResidencySet_commit,
    &_MTLCommandQueue_addResidencySet,
    &_MTLDevice_newHeap,
    &_MTLDevice_heapBufferSizeAndAlign,
    &_MTLDevice_heapTextureSizeAndAlign,
    &_MTLHeap_newBuffer,
    &_MTLHeap_newTexture,
    &_MTLDevice_newIndirectCommandBuffer,
    &_MTLDevice_newLibraryWithSource,
    &_MTLTexture_getBytes,
    &_WMTSetShaderCompileThread,
    &_MetalLayer_getPresentStats,
    &_WMTCompletionMonitor_create,
    &_WMTCompletionMonitor_destroy,
    &_MTLCommandBuffer_addCompletionMonitor,
    &_WMTCompletionMonitor_wait,
    &_MTLResidencySet_create,
    &_MTLResidencySet_destroy,
    &_MTLResidencySet_updateBatch,
    &_MTLCommandBuffer_encodeBatch,
    &_WMT4Backend_create,
    &_WMT4Backend_destroy,
    &_WMT4Backend_submitBatch,
    &_WMT4Backend_getInfo,
    &_WMT4Backend_submitBatchEx,
    &_WMT4Backend_createCounterHeap,
    &_WMT4CounterHeap_resolve,
    &_WMT4Backend_newSpatialScaler,
    &_WMT4Backend_submitBatchPresent,
};
#endif
