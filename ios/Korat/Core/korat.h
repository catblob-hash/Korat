// What the core gives the interface (app/src/phone/mod.rs says what each does). All of it on the main thread, but where a line says otherwise.
#ifndef KORAT_H
#define KORAT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    // from any thread
    void (*_Nonnull wake)(void);
    // from any thread but the main one; pixels from malloc, which the core frees
    uint8_t *_Nullable (*_Nonnull poster)(const char *_Nonnull path, uint32_t side, uint32_t *_Nonnull w, uint32_t *_Nonnull h);
} KoratHost;

// Off the main thread, release with korat_free.
uint8_t *_Nonnull korat_preview(const char *_Nonnull dir, const char *_Nonnull hash, size_t *_Nonnull len);
void korat_start(const char *_Nonnull dir, KoratHost host);
void korat_free(uint8_t *_Nullable p, size_t len);
uint8_t *_Nonnull korat_ask(const uint8_t *_Nonnull p, size_t n, size_t *_Nonnull len);
uint8_t *_Nonnull korat_tick(size_t *_Nonnull len);

bool korat_attach(void *_Nonnull layer, uint32_t w, uint32_t h, float scale);
void korat_detach(void);
void korat_resize(uint32_t w, uint32_t h, float scale);
void korat_front(bool front);
double korat_frame(void *_Nullable drawable);

void korat_pan(float dx, float dy);
void korat_zoom(float k, float x, float y);
void korat_view(float *_Nonnull x, float *_Nonnull y, float *_Nonnull zoom);
void korat_look(float x, float y, float zoom);
bool korat_pull(float x, float y);

uint8_t *_Nullable korat_picture(uint64_t job, uint32_t side, uint32_t *_Nonnull w, uint32_t *_Nonnull h, size_t *_Nonnull len);
// off the main thread
uint8_t *_Nullable korat_turned(const char *_Nonnull path, float yaw, float pitch, float zoom, uint32_t side, uint32_t *_Nonnull w, uint32_t *_Nonnull h, size_t *_Nonnull len);
uint8_t *_Nullable korat_icon(const char *_Nonnull name, uint32_t px, size_t *_Nonnull len);
bool korat_at_work(void);

#endif
