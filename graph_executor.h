#pragma once

#include "ggml-backend.h"

struct graph_executor;

graph_executor * executor_create(int n_threads);
void executor_free(graph_executor * ctx);
ggml_status executor_compute(graph_executor * ctx, ggml_cgraph * graph,
                             ggml_abort_callback abort, void * abort_data);
