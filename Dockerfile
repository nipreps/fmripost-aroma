# fMRIPost-AROMA Docker Container Image distribution
#
# MIT License
#
# Copyright (c) The NiPreps Developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Ubuntu 22.04 LTS - Jammy
ARG BASE_IMAGE=ubuntu:jammy-20240125

#
# Build pixi environment
# The default environment includes Python and the scientific stack (conda-forge),
# FSL (fslconda), ANTs, Node.js (for svgo), and fMRIPost-AROMA.
#
FROM ghcr.io/prefix-dev/pixi:0.85.0 AS build
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    ca-certificates \
                    git && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*
# Run post-link scripts during install, but use global to keep out of source tree
RUN pixi config set --global run-post-link-scripts insecure

# Install dependencies before the package itself to leverage caching
RUN mkdir /app
COPY pixi.lock pyproject.toml /app
WORKDIR /app
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e default --frozen --skip fmripost-aroma
RUN --mount=type=cache,target=/root/.npm pixi run --as-is -e default npm install -g svgo@^3.2.0
# Note that PATH gets hard-coded. Remove it and re-apply in final image
RUN pixi shell-hook -e default --as-is | grep -v PATH > /shell-hook.sh

# Finally, install the package
COPY . /app
RUN --mount=type=cache,target=/root/.cache/rattler pixi install -e default --frozen

#
# Download stages
#

# Utilities for downloading packages
FROM ${BASE_IMAGE} AS downloader
# Bump the date to current to refresh curl/certificates/etc
RUN echo "2023.07.20"
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    bzip2 \
                    ca-certificates \
                    curl \
                    unzip && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# AFNI
FROM downloader AS afni
# Bump the date to current to update AFNI
RUN echo "2023.07.20"
RUN mkdir -p /opt/afni-latest \
    && curl -fsSL --retry 5 https://afni.nimh.nih.gov/pub/dist/tgz/linux_openmp_64.tgz \
    | tar -xz -C /opt/afni-latest --strip-components 1 \
    --exclude "linux_openmp_64/*.gz" \
    --exclude "linux_openmp_64/funstuff" \
    --exclude "linux_openmp_64/shiny" \
    --exclude "linux_openmp_64/afnipy" \
    --exclude "linux_openmp_64/lib/RetroTS" \
    --exclude "linux_openmp_64/lib_RetroTS" \
    --exclude "linux_openmp_64/meica.libs" \
    # Keep only what we use
    && find /opt/afni-latest -type f -not -name "3dTshift" -delete

# BIDS validator (version 3): the Deno runtime and the validator's bundle from PyPI
FROM downloader AS bids_validator
ARG DENO_VERSION=2.9.9
ARG DENO_SHA256=96d071a7efe3104f3aab665ea4cfd7be8268a9b0e1ecdb4648b0108da91dd909
ARG BIDS_VALIDATOR_VERSION=3.1.1
ARG BIDS_VALIDATOR_SHA256=45e37e791f4fec10fd421055b7252171284a36dbdd368848b211f9b4f22fc415
RUN mkdir -p /opt/bids-validator/bin \
    && curl -fsSL --retry 5 -o /tmp/deno.zip \
         "https://github.com/denoland/deno/releases/download/v${DENO_VERSION}/deno-x86_64-unknown-linux-gnu.zip" \
    && echo "${DENO_SHA256}  /tmp/deno.zip" | sha256sum -c - \
    && unzip -q /tmp/deno.zip -d /opt/bids-validator \
    && curl -fsSL --retry 5 -o /tmp/bids_validator.whl \
         "https://files.pythonhosted.org/packages/py3/b/bids-validator-deno/bids_validator_deno-${BIDS_VALIDATOR_VERSION}-py3-none-any.whl" \
    && echo "${BIDS_VALIDATOR_SHA256}  /tmp/bids_validator.whl" | sha256sum -c - \
    && unzip -q -j /tmp/bids_validator.whl \
         bids_validator_deno/bids-validator.js \
         "bids_validator_deno-${BIDS_VALIDATOR_VERSION}.dist-info/licenses/LICENSE" \
         -d /opt/bids-validator \
    && printf '%s\n' '#!/bin/sh' \
         'exec /opt/bids-validator/deno run --no-config --allow-read --allow-env --allow-net --allow-write --allow-run=git /opt/bids-validator/bids-validator.js "$@"' \
         > /opt/bids-validator/bin/bids-validator-deno \
    && chmod 755 /opt/bids-validator/bin/bids-validator-deno \
    && rm /tmp/deno.zip /tmp/bids_validator.whl \
    && /opt/bids-validator/bin/bids-validator-deno --version

#
# Pre-fetch templates
#
FROM ghcr.io/astral-sh/uv:python3.14-alpine AS templates
ENV TEMPLATEFLOW_HOME="/templateflow"
# Match the version in pixi.lock, since the main environment reads these templates
RUN uv pip install --system templateflow==25.1.2
COPY scripts/fetch_templates.py fetch_templates.py
RUN python fetch_templates.py

#
# Main stage
#
FROM ${BASE_IMAGE} AS fmripost_aroma

# Configure apt
ENV DEBIAN_FRONTEND="noninteractive" \
    LANG="en_US.UTF-8" \
    LC_ALL="en_US.UTF-8"

# Some baseline tools; bc is needed for FreeSurfer, so don't drop it
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
                    bc \
                    ca-certificates \
                    curl \
                    gcc \
                    git \
                    gnupg \
                    libc-dev \
                    lsb-release \
                    netbase \
                    xvfb && \
    apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Configure PPAs for libpng12 and libxp6
RUN GNUPGHOME=/tmp gpg --keyserver hkps://keyserver.ubuntu.com --no-default-keyring --keyring /usr/share/keyrings/linuxuprising.gpg --recv 0xEA8CACC073C3DB2A \
    && GNUPGHOME=/tmp gpg --keyserver hkps://keyserver.ubuntu.com --no-default-keyring --keyring /usr/share/keyrings/zeehio.gpg --recv 0xA1301338A3A48C4A \
    && echo "deb [signed-by=/usr/share/keyrings/linuxuprising.gpg] https://ppa.launchpadcontent.net/linuxuprising/libpng12/ubuntu jammy main" > /etc/apt/sources.list.d/linuxuprising.list \
    && echo "deb [signed-by=/usr/share/keyrings/zeehio.gpg] https://ppa.launchpadcontent.net/zeehio/libxp/ubuntu jammy main" > /etc/apt/sources.list.d/zeehio.list

# Dependencies for AFNI; requires a discontinued multiarch-support package from bionic (18.04)
RUN apt-get update -qq \
    && apt-get install -y -q --no-install-recommends \
           ed \
           gsl-bin \
           libglib2.0-0 \
           libglu1-mesa-dev \
           libglw1-mesa \
           libgomp1 \
           libjpeg62 \
           libpng12-0 \
           libxm4 \
           libxp6 \
           netpbm \
           tcsh \
           xfonts-base \
           xvfb \
    && curl -sSL --retry 5 -o /tmp/multiarch.deb http://archive.ubuntu.com/ubuntu/pool/main/g/glibc/multiarch-support_2.27-3ubuntu1.5_amd64.deb \
    && dpkg -i /tmp/multiarch.deb \
    && rm /tmp/multiarch.deb \
    && apt-get install -f \
    && apt-get clean && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* \
    && gsl2_path="$(find / -name 'libgsl.so.19' || printf '')" \
    && if [ -n "$gsl2_path" ]; then \
         ln -sfv "$gsl2_path" "$(dirname $gsl2_path)/libgsl.so.0"; \
    fi \
    && ldconfig

# Install files from stages
COPY --from=afni /opt/afni-latest /opt/afni-latest

# AFNI config
ENV PATH="/opt/afni-latest:$PATH" \
    AFNI_IMSAVE_WARNINGS="NO" \
    AFNI_PLUGINPATH="/opt/afni-latest"

# BIDS validator
COPY --from=bids_validator /opt/bids-validator /opt/bids-validator
ENV PATH="/opt/bids-validator/bin:$PATH" \
    DENO_NO_UPDATE_CHECK=1

# Create a shared $HOME directory
RUN useradd -m -s /bin/bash -G users fmripost_aroma
WORKDIR /home/fmripost_aroma
ENV HOME="/home/fmripost_aroma" \
    LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"

# The environment must keep its build path: conda packages hard-code their prefix
COPY --link --from=build /app/.pixi/envs/default /app/.pixi/envs/default
COPY --link --from=build /shell-hook.sh /shell-hook.sh
RUN cat /shell-hook.sh >> $HOME/.bashrc
ENV PATH="/app/.pixi/envs/default/bin:$PATH" \
    CPATH="/app/.pixi/envs/default/include:$CPATH" \
    LD_LIBRARY_PATH="/app/.pixi/envs/default/lib:$LD_LIBRARY_PATH"

# Connectome Workbench, for surface and CIFTI outputs; fail the build if it does not run
RUN wb_command -version

# Templates that (nearly) every run uses; see scripts/fetch_templates.py
COPY --link --from=templates /templateflow /home/fmripost_aroma/.cache/templateflow
RUN chmod -R go=u $HOME/.cache/templateflow

# FSL environment
ENV LANG="C.UTF-8" \
    LC_ALL="C.UTF-8" \
    PYTHONNOUSERSITE=1 \
    FSLDIR="/app/.pixi/envs/default" \
    FSLOUTPUTTYPE="NIFTI_GZ" \
    FSLMULTIFILEQUIT="TRUE" \
    FSLLOCKDIR="" \
    FSLMACHINELIST="" \
    FSLREMOTECALL="" \
    FSLGECUDAQ="cuda.q"

# Unless otherwise specified each process should only use one thread - nipype
# will handle parallelization
ENV MKL_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

RUN find $HOME -type d -exec chmod go=u {} + && \
    find $HOME -type f -exec chmod go=u {} + && \
    rm -rf $HOME/.npm $HOME/.conda $HOME/.empty

# For detecting the container
ENV IS_DOCKER_8395080871=1

RUN ldconfig
WORKDIR /tmp
ENTRYPOINT ["/app/.pixi/envs/default/bin/fmripost-aroma"]

ARG BUILD_DATE
ARG VCS_REF
ARG VERSION
LABEL org.label-schema.build-date=$BUILD_DATE \
      org.label-schema.name="fMRIPost-AROMA" \
      org.label-schema.description="fMRIPost-AROMA - fMRI post-processing with AROMA" \
      org.label-schema.url="https://fmripost_aroma.org" \
      org.label-schema.vcs-ref=$VCS_REF \
      org.label-schema.vcs-url="https://github.com/nipreps/fmripost_aroma" \
      org.label-schema.version=$VERSION \
      org.label-schema.schema-version="1.0"
