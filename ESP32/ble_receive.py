"""Receive project BLE notifications with the local Python environment."""

import asyncio
import struct
import sys

from bleak import BleakClient, BleakScanner

NAME = "Badminton-IMU-01"
LEGACY_NAME = "Badminton-IMU"
SERVICE_UUID = "e3180c11-41ae-4c18-8ec5-522e6c753ef7"
DATA_UUID = "e3180c12-41ae-4c18-8ec5-522e6c753ef7"
PACKET = struct.Struct("<BBHI6h")


async def main():
    device = await BleakScanner.find_device_by_filter(
        lambda d, a: d.name in (NAME, LEGACY_NAME) or a.local_name in (NAME, LEGACY_NAME)
        or SERVICE_UUID in [s.lower() for s in a.service_uuids],
        timeout=10.0,
    )
    if device is None:
        print("Device not found: check MPU6050_OK and Bluetooth adapter.")
        return 1
    count = 0
    gaps = 0
    last = None

    def on_data(_sender, data):
        nonlocal count, gaps, last
        if len(data) != PACKET.size:
            print(f"Unexpected length: {len(data)}")
            return
        version, flags, seq, ms, *axes = PACKET.unpack(data)
        if version not in (1, 2) or flags != 0:
            print(f"Unexpected protocol: {version}, {flags}")
            return
        if last is not None:
            gaps += (seq - last - 1) & 0xffff
        last = seq
        count += 1
        if count <= 5 or count % 50 == 0:
            print(f"v{version} seq={seq} ms={ms} raw={axes} count={count} gaps={gaps}")

    async with BleakClient(device) as client:
        print(f"Connected to {device.name}; receiving for 15 seconds...")
        await client.start_notify(DATA_UUID, on_data)
        await asyncio.sleep(15)
        await client.stop_notify(DATA_UUID)
    print(f"Received {count}, sequence gaps {gaps}")
    return 0 if count else 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except Exception as exc:
        print(f"BLE error: {exc}", file=sys.stderr)
        sys.exit(1)
