FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    wget \
    ca-certificates \
    gnupg \
    lsb-release \
    software-properties-common \
    pkg-config \
    zip \
    unzip \
    patch \
    rsync \
    python3 \
    python3-dev \
    python3-pip \
    python3-setuptools \
    gdb \
    vim \
    less \
    tmux \
 && rm -rf /var/lib/apt/lists/*

RUN wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh \
 && chmod +x /tmp/llvm.sh \
 && /tmp/llvm.sh 19 \
 && apt-get update && apt-get install -y --no-install-recommends \
    clang-19 \
    lld-19 \
    libomp-19-dev \
 && rm -rf /var/lib/apt/lists/* /tmp/llvm.sh

ARG BAZELISK_VERSION=v1.26.0
RUN wget -qO /usr/local/bin/bazel \
    https://github.com/bazelbuild/bazelisk/releases/download/${BAZELISK_VERSION}/bazelisk-linux-amd64 \
 && chmod +x /usr/local/bin/bazel

ARG YQ_VERSION=v4.50.1
RUN wget -qO /usr/local/bin/yq \
    https://github.com/mikefarah/yq/releases/download/${YQ_VERSION}/yq_linux_amd64 \
 && chmod +x /usr/local/bin/yq

RUN python3 -m pip install --upgrade pip && \
    pip3 install --no-cache-dir numpy

# rules_python's local_runtime_repo looks for an interpreter named "python".
RUN ln -sf /usr/bin/python3 /usr/bin/python

ENV CC=clang-19
ENV CXX=clang++-19

WORKDIR /work
