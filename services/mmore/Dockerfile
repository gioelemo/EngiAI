# Thin derived image over the official upstream MMORE release.
#
# This is NOT a source build: it starts from the pinned upstream image and
# applies one dependency pin on top. Everything else -- the package, the
# models, the entrypoint -- comes from upstream unchanged.
#
# WHY THIS EXISTS
# ---------------
# `mmore live-retrieval` cannot start on the stock v2.0.0 image. Its index
# router calls register_all_processors(preload=True), which loads marker's PDF
# pipeline, which loads the surya `texify` model. Loading that model's config
# crashes:
#
#     File "transformers/configuration_utils.py", line 893, in to_diff_dict
#       class_config_dict = self.__class__().to_dict() ...
#     File "surya/recognition/model/config.py", line 17, in __init__
#       encoder_config = kwargs.pop("encoder")
#     KeyError: 'encoder'
#
# transformers >= 4.53 instantiates the config class with NO arguments inside
# to_diff_dict(), while surya's subclass requires `encoder` in kwargs. The
# crash is reached through `logger.info(f"Model config {config}")`, whose
# f-string is evaluated eagerly, so log level does not avoid it.
#
# The root cause is a loose upper bound upstream: surya-ocr 0.13.1 declares
# `transformers >=4.41.0,<5.0.0`, and mmore's lockfile resolved 4.57.6.
#
# Bisected on 2026-08-03 against the pinned image:
#     4.57.6  KeyError    4.56.2  KeyError    4.53.3  KeyError
#     4.51.3  OK          4.49.0  OK
#
# 4.51.3 is chosen as the newest working version. It is also the exact lower
# bound of the strictest requirement among installed packages
# (`transformers<5.7.0,>=4.51.3`), so it satisfies every declared constraint.
# `uv pip install --dry-run` confirms only transformers and tokenizers move.
#
# REMOVE THIS FILE when upstream tightens the bound or surya gives `encoder` a
# default. Test by pointing docker-compose.yml back at MMORE_IMAGE directly and
# running `make test-mmore-live`.

ARG MMORE_BASE_IMAGE=ghcr.io/epflight/mmore:sha-0048cc6-cpu
FROM ${MMORE_BASE_IMAGE}

# Fix 0: install a system CA bundle.
#
# The upstream image ships none at all -- /etc/ssl/certs is empty and
# ca-certificates is not installed. Python code mostly gets away with it
# because requests bundles certifi, but anything reading the *system* trust
# store fails hard:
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

# Fix 1: pin transformers (see the analysis above).
RUN uv pip install --no-cache "transformers==4.51.3"

# Fix 2: pre-download NLTK's punkt tokenizer.
#
# MMORE's postprocessor chunks by sentence, which needs NLTK `punkt_tab`. The
# stock image ships no nltk_data, and NLTK cannot fetch it at run time:
#
#     [nltk_data] Error loading punkt_tab: <urlopen error [SSL:
#     [nltk_data]     CERTIFICATE_VERIFY_FAILED] certificate verify failed:
#     [nltk_data]     unable to get local issuer certificate>
#
# NLTK downloads via stdlib urllib, which uses the system CA store; the image
# has no CA bundle installed, so verification fails. (S3 model downloads work
# because those go through requests, which bundles certifi.) Pointing
# SSL_CERT_FILE at certifi's bundle for this one command fixes it, and baking
# the data in means the container never needs the network for it.
RUN SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')" \
    python -c "import nltk; nltk.download('punkt_tab'); nltk.download('punkt')"

# Fix 3: stop the index API eagerly preloading every processor's models.
#
# run_index_api.py calls `register_all_processors(preload=True)` at startup,
# which instantiates EVERY registered processor and loads its models up front
# -- marker's six PDF models, Whisper for audio/video, and the rest -- whether
# or not they are ever used. On this deployment that puts the service at
# ~14.4 GiB resident before it has served a single request, leaving too little
# headroom to process a PDF: memory peaks at ~17.5 GiB of the 19.5 GiB
# available and the container is killed mid-job. The client sees the upload
# die as "Connection reset by peer".
#
# `preload` defaults to False in the library itself
# (process/processors/__init__.py), and the pre-v2 stack loaded processors
# lazily -- which is why the same machine handled these PDFs before. This
# restores that behaviour: each processor's models load on first use.
RUN sed -i 's/register_all_processors(preload=True)/register_all_processors(preload=False)/' \
        /app/src/mmore/run_index_api.py \
 && grep -q 'register_all_processors(preload=False)' /app/src/mmore/run_index_api.py
