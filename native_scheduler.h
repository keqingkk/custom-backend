#pragma once

#include "ggml-backend.h"

struct native_context;

native_context * native_init(int n_threads);
void native_free(native_context * ctx);
ggml_status native_compute(native_context * ctx, ggml_cgraph * graph,
                           ggml_abort_callback abort, void * abort_data);
