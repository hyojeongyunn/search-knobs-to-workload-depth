FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gfortran \
    cmake \
    git \
    ccache \
    gdb \
    vim \
    less \
    pkg-config \
    libaio-dev \
    libgoogle-perftools-dev \
    clang-format \
    libboost-all-dev \
    libmkl-full-dev \
    libgoogle-glog-dev \
    libgflags-dev \
    libfmt-dev \
    libgtest-dev \
    googletest \
    python3 \
    python3-pip \
    python3-dev \
    python3-setuptools \
    wget \
    curl \
    tmux \
 && rm -rf /var/lib/apt/lists/*

# Ubuntu's GTest packages ship sources only, so build the libraries.
RUN cd /usr/src/googletest && \
    cmake . && \
    make && \
    cp lib/*.a /usr/lib/ && \
    mkdir -p /usr/local/lib && \
    cp lib/*.a /usr/local/lib/

RUN python3 -m pip install --upgrade pip && \
    pip3 install --no-cache-dir \
    numpy \
    pyyaml \
    pandas \
    tqdm

RUN ln -sf /usr/bin/python3 /usr/bin/python

ENV MKL_THREADING_LAYER=GNU
ENV MKL_INTERFACE_LAYER=LP64

WORKDIR /work