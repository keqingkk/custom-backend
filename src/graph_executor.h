#pragma once

#include "ggml-backend.h"

struct graph_executor;

graph_executor * executor_create(int n_threads, ggml_backend_buffer_type_t workspace_type);
void executor_free(graph_executor * ctx);
ggml_status executor_compute(graph_executor * ctx, ggml_cgraph * graph,
                             ggml_abort_callback abort, void * abort_data);
