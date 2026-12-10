# Copyright (C) The DDC development team, see COPYRIGHT.md file
#
# SPDX-License-Identifier: MIT

FROM ubuntu:resolute@sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd

LABEL "org.opencontainers.image.source"="https://github.com/CExA-project/ddc"

COPY bash_run.sh /bin/
ENV BASH_ENV=/etc/profile
SHELL ["/bin/bash", "-c"]

RUN chmod +x /bin/bash_run.sh \
 && export DEBIAN_FRONTEND=noninteractive \
 && echo tzdata tzdata/Areas string Etc | debconf-set-selections \
 && echo tzdata tzdata/Zones/Etc string UTC | debconf-set-selections \
 && apt-get update --yes \
 && apt-get install --yes --no-install-recommends \
    apt-transport-https \
    apt-utils \
    ca-certificates \
    wget \
 && apt-get update --yes \
 && apt-get install --yes --no-install-recommends \
    clang \
    cm-super-minimal \
    doxygen-latex \
    ghostscript \
    graphviz \
 && apt-get purge --yes \
    apt-transport-https \
 && apt-get autoremove --yes \
 && apt-get clean --yes \
 && apt-get autoclean --yes \
 && rm --force --recursive /var/lib/apt/lists/* \
 && useradd --create-home --home-dir /data --user-group ci

RUN apt-get update --yes \
 && apt-get install --yes --no-install-recommends \
    file \
    bzip2 \
    ca-certificates \
    g++ \
    gcc \
    gfortran \
    git \
    gzip \
    lsb-release \
    patch \
    python3 \
    tar \
    unzip \
    xz-utils \
    zstd

USER ci:ci
WORKDIR /data

COPY spack-env /data/spack-env
RUN git clone --branch v1.2.2 --depth 1 https://github.com/spack/spack.git \
 && . /data/spack/share/spack/setup-env.sh \
 && spack env create ddc /data/spack-env/spack-cpu.yaml \
 && spack --env ddc repo update \
 && spack --env ddc install --fail-fast

ENTRYPOINT ["/bin/bash_run.sh"]
CMD ["/bin/bash", "-li"]
