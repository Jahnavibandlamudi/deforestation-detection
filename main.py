"""Generate demo data, train a U-Net, and export change-detection results."""
import argparse
import errno
import json
import socket
from pathlib import Path
import rasterio
from src.generate_demo_data import DEMO_DIR, generate_demo
from src.train import train, CHECKPOINT
from src.change_detection import detect


def serve_dashboard(port: int) -> None:
    """Start the local dashboard on the first available port."""
    import uvicorn

    for candidate in range(port, min(port + 11, 65536)):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.bind(('127.0.0.1', candidate))
        except OSError as exc:
            listener.close()
            if exc.errno in (errno.EADDRINUSE, 10048):
                continue
            raise
        actual_port = listener.getsockname()[1]
        print(f'\nOpen Forest Watch: http://localhost:{actual_port}', flush=True)
        print('Press Ctrl+C to stop the dashboard.\n', flush=True)
        try:
            config = uvicorn.Config('server:app', host='127.0.0.1', port=actual_port)
            uvicorn.Server(config).run(sockets=[listener])
        finally:
            listener.close()
        return
    raise RuntimeError(f'No available port starting at {port}. Try --port with another number.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--refresh-demo', action='store_true')
    parser.add_argument('--demo', action='store_true', help='Use synthetic imagery even when serving')
    parser.add_argument('--t1', type=Path)
    parser.add_argument('--t2', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--skip-training', action='store_true', help='Use an existing checkpoint')
    parser.add_argument('--serve', action='store_true', help='Start the dashboard after processing')
    parser.add_argument('--port', type=int, default=8000, help='Preferred dashboard port (default 8000)')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if bool(args.t1) != bool(args.t2):
        parser.error('--t1 and --t2 must be supplied together')
    if args.demo and args.t1:
        parser.error('--demo cannot be combined with --t1 and --t2')
    sample = Path('data/sentinel_sample')
    use_sample = (args.serve and not args.t1 and not args.demo and not args.refresh_demo
                  and all((sample / f'{date}.tif').exists() for date in ('t1', 't2')))
    if not args.t1 or not args.skip_training:
        required = [DEMO_DIR / f'{name}.tif' for name in ('t1', 't2', 't1_mask', 't2_mask')]
        if args.refresh_demo or not all(p.exists() for p in required):
            generate_demo()
    source = sample if use_sample else DEMO_DIR
    t1, t2 = args.t1 or source / 't1.tif', args.t2 or source / 't2.tif'
    if not args.skip_training:
        if not (DEMO_DIR / 't1_mask.tif').exists():
            generate_demo()
        with rasterio.open(t1) as src:
            channels = src.count
        train(args.epochs, DEMO_DIR, args.checkpoint, channels)
    summary = detect(t1, t2, args.checkpoint)
    print(json.dumps({k: summary[k] for k in ('forest_cover_pct', 'cleared_km2', 'alert_count')}, indent=2))
    if args.serve:
        serve_dashboard(args.port)
    else:
        print('Dashboard: python main.py --skip-training --serve')


if __name__ == '__main__':
    main()
