/* finewine_shader_activity.h - FineWine shader-compile activity, ABI version 1 (size 72 adds pipelines).
 * The block is defined and exported by Wine's win32u.so; winemac.drv draws an overlay from it.
 * Graphics layers (DXMT, mtld3d, MoltenVK, KosmicKrisp) copy this file verbatim.
 * Per compile: two atomic adds and one atomic load. No locks, no allocation, no syscalls.
 * One dlsym per translation unit, retried at most once every 256 calls while the symbol is missing. */
#ifndef FINEWINE_SHADER_ACTIVITY_H
#define FINEWINE_SHADER_ACTIVITY_H
#include <stdint.h>
#include <stddef.h>
#include <dlfcn.h>
#define FINEWINE_SHADER_ACTIVITY_SYMBOL  "finewine_shader_activity"
#define FINEWINE_SHADER_ACTIVITY_VERSION 1
#ifdef __cplusplus
extern "C" {
#endif
struct finewine_shader_activity
{
    uint32_t version;      /* FINEWINE_SHADER_ACTIVITY_VERSION */
    uint32_t size;         /* sizeof(struct finewine_shader_activity) */
    uint64_t started;      /* atomic: Metal compiles begun in this process */
    uint64_t finished;     /* atomic: Metal compiles ended (success or failure) */
    int64_t  queued;       /* atomic: known pending work not yet started (optional) */
    uint32_t sleeping;     /* atomic: 1 = overlay idle, the next begin must call wake() */
    uint32_t reserved;     /* 0 */
    void   (*wake)(void);  /* atomic: set by winemac once Cocoa runs, NULL before.
                              Only signals a CFRunLoopSource: thread-safe, no allocation, never blocks. */
    /* Since size 72 (48 before). Whole pipelines, for layers that build them from a shader cache too
     * (KosmicKrisp): a pipeline served from the cache makes no Metal compile at all. */
    uint64_t pipelines_started;   /* atomic: pipeline creations begun */
    uint64_t pipelines_finished;  /* atomic: pipeline creations ended */
    uint64_t pipelines_cached;    /* atomic: of those ended, served whole from a shader cache */
};
static inline struct finewine_shader_activity *finewine_shader_activity_get(void)
{
    static struct finewine_shader_activity *cached;
    static uint32_t misses;
    struct finewine_shader_activity *a = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (a) return a;
    if (__atomic_load_n(&misses, __ATOMIC_RELAXED) && (__atomic_fetch_add(&misses, 1, __ATOMIC_RELAXED) & 255)) return NULL;
    a = (struct finewine_shader_activity *)dlsym(RTLD_DEFAULT, FINEWINE_SHADER_ACTIVITY_SYMBOL);
    if (!a || a->version != FINEWINE_SHADER_ACTIVITY_VERSION || a->size < sizeof(*a)) { __atomic_store_n(&misses, 1, __ATOMIC_RELAXED); return NULL; }
    __atomic_store_n(&cached, a, __ATOMIC_RELEASE);
    return a;
}
static inline struct finewine_shader_activity *finewine_shader_compile_begin(void)
{
    struct finewine_shader_activity *a = finewine_shader_activity_get();
    if (!a) return NULL;
    __atomic_fetch_add(&a->started, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&a->sleeping, __ATOMIC_SEQ_CST) &&
        __atomic_exchange_n(&a->sleeping, 0, __ATOMIC_SEQ_CST))
    {
        void (*wake)(void) = __atomic_load_n(&a->wake, __ATOMIC_ACQUIRE);
        if (wake) wake();
    }
    return a;
}
static inline void finewine_shader_compile_end(struct finewine_shader_activity *a)
{
    if (a) __atomic_fetch_add(&a->finished, 1, __ATOMIC_RELEASE);
}
static inline struct finewine_shader_activity *finewine_shader_pipeline_begin(void)
{
    struct finewine_shader_activity *a = finewine_shader_activity_get();
    if (!a) return NULL;
    __atomic_fetch_add(&a->pipelines_started, 1, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&a->sleeping, __ATOMIC_SEQ_CST) &&
        __atomic_exchange_n(&a->sleeping, 0, __ATOMIC_SEQ_CST))
    {
        void (*wake)(void) = __atomic_load_n(&a->wake, __ATOMIC_ACQUIRE);
        if (wake) wake();
    }
    return a;
}
static inline void finewine_shader_pipeline_end(struct finewine_shader_activity *a, int cached)
{
    if (!a) return;
    if (cached) __atomic_fetch_add(&a->pipelines_cached, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&a->pipelines_finished, 1, __ATOMIC_RELEASE);
}
static inline void finewine_shader_queue_add(int64_t delta)
{
    struct finewine_shader_activity *a = finewine_shader_activity_get();
    if (a) __atomic_fetch_add(&a->queued, delta, __ATOMIC_RELAXED);
}
#ifdef __cplusplus
}
#endif
#endif
