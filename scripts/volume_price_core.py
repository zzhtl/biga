"""BigA 正式基准命令行。"""
import argparse
from baseline_storage import encoded
from model_benchmark import entry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',nargs='?',default='baseline-live',choices=['baseline-live'])
    parser.add_argument('stage',nargs='?',default='run',
                        choices=['current','pool','prepare','preview','plan','run','review','status','replay','backtest','monthly'])
    parser.add_argument('--date')
    args=parser.parse_args()
    print(encoded(entry(args.stage,args.date)))


if __name__=='__main__':
    main()
