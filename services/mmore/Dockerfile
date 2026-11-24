# Thin derived image over the official upstream MMORE release.
#
# This is NOT a source build: it starts from the pinned upstream image and
# applies three small fixes on top. Everything else -- the package, the
# models, the entrypoint -- comes from upstream unchanged.
#
# WHY THIS EXISTS
# ---------------
# On the stock image, `mmore live-retrieval` cannot download its models on a
# cold cache (Fix 1), cannot chunk a document (Fix 2), and runs out of memory
# processing a PDF (Fix 3). Each fix records its crash, its evidence, and the
# condition for deleting it.
#
# A fourth fix, `transformers==4.51.3`, was removed with the bump to 349ef06.
# It worked around surya-ocr 0.13.1's recognition config, which raised
# `KeyError: 'encoder'` under transformers >= 4.53. surya-ocr 0.17.1 gives
# `encoder` a default (every surya config now instantiates with no
# arguments), and it requires transformers >= 4.56.1, so the old pin would now
# break it rather than fix it.
#
# REMOVE THIS FILE when upstream ships a CA bundle and the NLTK data and loads
# processors lazily. Test by pointing docker-compose.yml back at MMORE_IMAGE
# directly and running `make test-mmore-live` on a cold model cache.

ARG MMORE_BASE_IMAGE=ghcr.io/epflight/mmore:sha-349ef06-cpu
FROM ${MMORE_BASE_IMAGE}

# Fix 1: install a system CA bundle.
#
# The upstream image ships none at all -- /etc/ssl/certs is empty and
# ca-certificates is not installed (still true at 349ef06). Python code mostly
# gets away with it because requests bundles certifi, but anything reading the
# *system* trust store fails hard:
#
#   * huggingface_hub's Rust downloader (hf-xet) panics mid-download --
#       thread 'hf-xet-8' panicked ... called `Result::unwrap()` on an `Err`
#       value: ... No CA certificates were loaded from the system
#     leaving .incomplete blobs in the cache. The next load then reports the
#     misleading "does not appear to have a file named pytorch_model.bin but
#     there is a file for TensorFlow weights", and the service crash-loops.
#   * NLTK downloads via stdlib urllib and fails with CERTIFICATE_VERIFY_FAILED.
#
# This only appears on a COLD model cache, which is why it survived earlier
# testing: the cache carried over from the pre-migration stack, so nothing was
# downloaded at run time. On a fresh machine the service cannot start at all.
#
# Installing the real bundle fixes every consumer at once rather than
# threading SSL_CERT_FILE through each caller.
USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && update-ca-certificates \
 && rm -rf /var/lib/apt/lists/*
USER mmoreuser

# Fix 2: pre-download NLTK's punkt tokenizer.
#
# MMORE's postprocessor chunks by sentence, which needs NLTK `punkt_tab`. The
# stock image ships no nltk_data (still true at 349ef06), and NLTK cannot
# fetch it at run time:
#
#     [nltk_data] Error loading punkt_tab: <urlopen error [SSL:
#     [nltk_data]     CERTIFICATE_VERIFY_FAILED] certificate verify failed:
#     [nltk_data]     unable to get local issuer certificate>
#
# NLTK downloads via stdlib urllib, which uses the system CA store, and the
# image has no CA bundle (Fix 1). (S3 model downloads work because those go
# through requests, which bundles certifi.) Pointing SSL_CERT_FILE at certifi's
# bundle for this one command fixes it, and baking the data in means the
# container never needs the network for it.
RUN SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')" \
    python -c "import nltk; nltk.download('punkt_tab'); nltk.download('punkt')"

# Fix 3: stop the index API eagerly preloading every processor's models.
#
# run_index_api.py calls `register_all_processors(preload=True)` at startup
# (still true at 349ef06), which instantiates EVERY registered processor and
# loads its models up front -- marker's PDF models, Whisper for audio/video,
# and the rest -- whether or not they are ever used. On this deployment that
# puts the service at ~14.4 GiB resident before it has served a single
# request, leaving too little headroom to process a PDF: memory peaks at
# ~17.5 GiB of the 19.5 GiB available and the container is killed mid-job.
# The client sees the upload die as "Connection reset by peer".
#
# `preload` defaults to False in the library itself
# (process/processors/__init__.py), and the pre-v2 stack loaded processors
# lazily -- which is why the same machine handled these PDFs before. This
# restores that behaviour: each processor's models load on first use.
RUN sed -i 's/register_all_processors(preload=True)/register_all_processors(preload=False)/' \
        /app/src/mmore/run_index_api.py \
 && grep -q 'register_all_processors(preload=False)' /app/src/mmore/run_index_api.py
