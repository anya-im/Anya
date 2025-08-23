FROM python:3.13-slim AS builder
WORKDIR /opt/anya/

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY setup.py requirements.txt ./

RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip3 install --no-cache-dir -r requirements.txt

ADD anya ./anya
RUN python3 setup.py install

# runner
FROM python:3.13-slim

WORKDIR /opt/anya/

COPY --from=builder /usr/local/lib/python3.13/site-packages/ /usr/local/lib/python3.13/site-packages/
COPY --from=builder /usr/local/bin/anya /usr/local/bin/anya

ENTRYPOINT ["anya"]
