import os
import pandas as pd
import argparse

def concatallauglogfiles(path):
    """
    unifyauglog çağırıyor bunu tüm makinalarda augloglar allauglogs içine toplandıktan sonra onların hepsi concat edilip auglog güncelleniyor
    Args:
        path: home'a göre olmalı balistika/dataset_offline/prepared/0 gibi örneğin

    Returns:

    """
    os.chdir(os.path.join(os.path.expanduser("~"),path))
    auglog = pd.concat([pd.read_pickle("allauglogs/"+x) for x in os.listdir("allauglogs") if x.endswith(".pkl")], axis=0)
    auglog.reset_index(drop=True, inplace=True)
    os.rename("auglog.pkl","auglog_local.pkl")
    os.rename("auglog.csv", "auglog_local.csv")
    auglog.to_pickle("auglog.pkl")
    auglog.to_csv("auglog.csv", index=False)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, help="augpath from home location ex: balistika/dataset_offline/prepared/0")
    args = parser.parse_args()

    concatallauglogfiles(args.path)