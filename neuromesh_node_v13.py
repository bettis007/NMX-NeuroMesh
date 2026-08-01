# neuromesh_node_v13.py
# Phase VII TX FIX — REAL RF OUTPUT

import time
import socket
import json
import numpy as np
from hashlib import sha256
import jax
import jax.numpy as jnp
import signal
import sys

NODE_ID = "NODE_ALPHA"
DIFFICULTY = 3.0
BATCH_SIZE = 16384
UDP_PORT = 5005

# ================================
# NETWORK
# ================================
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
sock.bind(("", UDP_PORT))

peers = {}

def broadcast(msg):
    sock.sendto(json.dumps(msg).encode(), ("255.255.255.255", UDP_PORT))

def listen():
    sock.settimeout(0.001)
    try:
        data, _ = sock.recvfrom(65535)
        msg = json.loads(data.decode())
        peers[msg["node"]] = msg
    except:
        pass

# ================================
# SDR RX + TX (REAL FIX)
# ================================
SDR_ACTIVE = False

try:
    import SoapySDR
    from SoapySDR import SOAPY_SDR_RX, SOAPY_SDR_TX, SOAPY_SDR_CF32

    class SDR:
        def __init__(self):
            self.sdr = SoapySDR.Device(dict(driver="lime"))

            self.sdr.setSampleRate(SOAPY_SDR_RX, 0, 1e6)
            self.sdr.setFrequency(SOAPY_SDR_RX, 0, 915e6)
            self.sdr.setGain(SOAPY_SDR_RX, 0, 40)

            self.sdr.setSampleRate(SOAPY_SDR_TX, 0, 1e6)
            self.sdr.setFrequency(SOAPY_SDR_TX, 0, 915e6)
            self.sdr.setGain(SOAPY_SDR_TX, 0, 60)  # 🔥 increase TX power

            self.rx = self.sdr.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32)
            self.tx = self.sdr.setupStream(SOAPY_SDR_TX, SOAPY_SDR_CF32)

            self.sdr.activateStream(self.rx)
            self.sdr.activateStream(self.tx)

            self.buf = np.zeros(2048, dtype=np.complex64)

        def read(self):
            sr = self.sdr.readStream(self.rx, [self.buf], len(self.buf))
            if sr.ret > 0:
                power = np.abs(self.buf[:512]).astype(np.float32)
                return (power - np.mean(power)) / (np.std(power) + 1e-6)
            return np.random.randn(512).astype(np.float32)

        def transmit(self):
            # 🔥 continuous waveform (visible TX)
            t = np.arange(0, 4096)
            wave = np.exp(1j * 2 * np.pi * 0.01 * t).astype(np.complex64)

            # 🔥 hold TX ON for visible duration
            for _ in range(50):  # ~visible TX window
                self.sdr.writeStream(self.tx, [wave], len(wave))

            print("[RF TX] CONTINUOUS BURST SENT")

        def close(self):
            try:
                self.sdr.deactivateStream(self.rx)
                self.sdr.deactivateStream(self.tx)
                self.sdr.closeStream(self.rx)
                self.sdr.closeStream(self.tx)
            except:
                pass

    sdr = SDR()
    SDR_ACTIVE = True
    print("[RF] RX+TX ACTIVE")

except Exception as e:
    print("[RF] FALLBACK:", e)

def get_rf():
    return sdr.read() if SDR_ACTIVE else np.random.randn(512).astype(np.float32)

def rf_tx():
    if SDR_ACTIVE:
        sdr.transmit()

# ================================
# AI
# ================================
def ai_entropy(signal):
    return float(np.mean(signal) * np.std(signal))

# ================================
# HASH
# ================================
@jax.jit
def hash_batch(block_vec, nonce_batch, signal_vec, ai_val):
    nonce_term = jnp.sin(nonce_batch * 0.0003) + jnp.cos(nonce_batch * 0.0007)
    base = block_vec + signal_vec[:block_vec.shape[0]] * (1.0 + ai_val)
    expanded = base[None, :] + nonce_term[:, None]
    x = jnp.tanh(expanded)
    phase = jnp.sin(nonce_batch * 0.001)
    x = jnp.sin(x * (2.0 + ai_val) + phase[:, None])
    return jnp.sum(x, axis=1)

hash_batch(jnp.ones(64), jnp.arange(BATCH_SIZE), jnp.ones(512), 1.0)

# ================================
# NODE
# ================================
class Node:
    def __init__(self):
        self.prev_hash = "GENESIS"
        self.running = True

    def mine(self):
        block_vec = jnp.array(np.frombuffer(self.prev_hash.encode(), dtype=np.uint8), dtype=jnp.float32)
        nonce = 0

        while self.running:
            listen()

            rf = get_rf()
            ai_val = ai_entropy(rf[:64])
            signal = jnp.array(rf)

            nonce_batch = jnp.arange(nonce, nonce + BATCH_SIZE)
            scores = hash_batch(block_vec, nonce_batch, signal, ai_val)

            idx = int(jnp.argmin(jnp.abs(scores)))
            best = float(scores[idx])

            print(f"[MINING] {nonce} | best={best:.3f}")

            if abs(best) < DIFFICULTY:
                n = int(nonce_batch[idx])
                h = sha256((str(best)+str(n)).encode()).hexdigest()
                return n, h, best

            nonce += BATCH_SIZE

    def run(self):
        print("[INIT] Phase VII TX FIX")

        while self.running:
            n, h, s = self.mine()

            print(f"[BLOCK ✔] {h[:12]} | {n} | {s:.3f}")

            broadcast({"node": NODE_ID, "hash": h})

            # 🔥 REAL TX TRIGGER
            rf_tx()

            self.prev_hash = h

# ================================
# CLEAN EXIT
# ================================
node = Node()

def shutdown(sig, frame):
    print("\n[CLEAN SHUTDOWN]")
    node.running = False
    if SDR_ACTIVE:
        sdr.close()
    sys.exit(0)

signal.signal(signal.SIGINT, shutdown)

# ================================
# ENTRY
# ================================
if __name__ == "__main__":
    node.run()
