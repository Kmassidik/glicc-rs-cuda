#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <model.gguf> <mmproj.gguf> <image_path> <out_embd.bin>\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    const char* mmproj_path = argv[2];
    const char* img_path = argv[3];
    const char* out_path = argv[4];

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "Failed to load vocab from %s\n", model_path); return 2; }

    mtmd_context_params cparams = mtmd_context_params_default();
    cparams.use_gpu = (getenv("GLICC_VISION_GPU") != nullptr);
    cparams.n_threads = 16;
    cparams.warmup = false;
    cparams.print_timings = false;
    cparams.image_max_tokens = 256;

    mtmd_context* ctx = mtmd_init_from_file(mmproj_path, model, cparams);
    if (!ctx) { fprintf(stderr, "Failed to load mmproj %s\n", mmproj_path); return 3; }

    mtmd_bitmap* bmp = mtmd_helper_bitmap_init_from_file(ctx, img_path, false, mtmd_helper_init_opt_default()).bitmap;
    if (!bmp) { fprintf(stderr, "Failed to load image %s\n", img_path); return 4; }

    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const char* marker = mtmd_default_marker();
    mtmd_input_text txt = { marker, strlen(marker), false, true };
    const mtmd_bitmap* bmps[1] = { bmp };
    if (mtmd_tokenize(ctx, chunks, &txt, bmps, 1) != 0) {
        fprintf(stderr, "mtmd_tokenize failed\n"); return 5;
    }

    size_t n_chunks = mtmd_input_chunks_size(chunks);
    const mtmd_input_chunk* img_chunk = nullptr;
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            img_chunk = c;
            break;
        }
    }
    if (!img_chunk) { fprintf(stderr, "No image chunk found\n"); return 6; }

    if (mtmd_encode_chunk(ctx, img_chunk) != 0) {
        fprintf(stderr, "mtmd_encode_chunk failed\n"); return 7;
    }

    uint32_t n_tokens = (uint32_t)mtmd_input_chunk_get_n_tokens(img_chunk);
    uint32_t n_embd = (uint32_t)llama_model_n_embd(model);
    if (n_embd == 0) n_embd = 2048;
    const float* embd = mtmd_get_output_embd(ctx);
    if (!embd) { fprintf(stderr, "mtmd_get_output_embd returned null\n"); return 8; }

    FILE* fp = fopen(out_path, "wb");
    if (!fp) { fprintf(stderr, "Failed to open %s\n", out_path); return 9; }
    fwrite(&n_tokens, 4, 1, fp);
    fwrite(&n_embd, 4, 1, fp);
    fwrite(embd, sizeof(float), (size_t)n_tokens * n_embd, fp);
    fclose(fp);

    fprintf(stderr, "[glicc-vision-enc] OK n_tokens=%u n_embd=%u\n", n_tokens, n_embd);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
