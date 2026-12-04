"""Keep the ESP32-C3's serial port open (opening it resets the board), log every line
with a timestamp, and forward commands written to a FIFO.

The board is found by its USB id (Espressif 303a:1001), not by /dev/ttyACMn, whose
number changes when it is re-plugged. If the board drops off USB the bridge logs it
and reconnects when it comes back.

  python tools/serial_bridge.py --log serial.log --fifo serial.cmd
  echo -n i > serial.cmd        # send 'i' to the board
"""
import argparse
import glob
import os
import threading
import time

import serial

p = argparse.ArgumentParser()
p.add_argument("--port", default=None, help="explicit port; default: find the Espressif board")
p.add_argument("--log", required=True)
p.add_argument("--fifo", required=True)
a = p.parse_args()

if not os.path.exists(a.fifo):
    os.mkfifo(a.fifo)
log = open(a.log, "a", buffering=1)
t0 = time.time()
ser = None
lock = threading.Lock()


def note(text):
    log.write(f"{time.time() - t0:9.3f} {text}\n")


def find_port():
    if a.port:
        return a.port if os.path.exists(a.port) else None
    hits = sorted(glob.glob("/dev/serial/by-id/usb-Espressif*"))
    return hits[0] if hits else None


def reader():
    global ser
    buf = b""
    while True:
        if ser is None:
            port = find_port()
            if port is None:
                time.sleep(0.3)
                continue
            try:
                with lock:
                    ser = serial.Serial(port, 115200, timeout=0.1)
                note(f">>> connected {os.path.realpath(port)}")
            except (OSError, serial.SerialException):
                time.sleep(0.3)
                continue
        try:
            buf += ser.read(4096)
        except (OSError, serial.SerialException):
            note(">>> DISCONNECTED (board dropped off USB)")
            with lock:
                ser = None
            buf = b""
            continue
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            note(line.decode(errors="replace").rstrip())


threading.Thread(target=reader, daemon=True).start()
while True:                                   # reopen the FIFO after each writer closes it
    with open(a.fifo, "rb") as f:
        for chunk in iter(lambda: f.read(64), b""):
            with lock:
                if ser is None:
                    note(f">>> NOT SENT {chunk!r}: board not connected")
                    continue
                ser.write(chunk)
            note(f">>> sent {chunk!r}")
