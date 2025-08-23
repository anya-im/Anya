import argparse
import logging
from anya import AnyaServer

formatter = '%(asctime)s [%(name)s] %(levelname)s :  %(message)s'
logging.basicConfig(level=logging.INFO, format=formatter,)


def run():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument('-m', '--model', help='model path', default='AnyaLM')
    arg_parser.add_argument('-p', '--port', help='server port number', default=30055)
    args = arg_parser.parse_args()

    server = AnyaServer(args.model, args.port)
    server()


if __name__ == "__main__":
    run()
