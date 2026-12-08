
from Im2Match.train.folder import createfolder
import os
import shutil
import pandas as pd
import importlib.util
import sys

def main(baseaugid=50,subsetid=51,procedure="only9x19-ejectorratiomimic-testfrom1000.py",testpercent=0.1,valpercent=0):
    selfpath = os.path.dirname(os.path.abspath(__file__))

    subsetpath =  createfolder(os.path.join(selfpath, "..","..","dataset_offline","preparedsubsets",str(subsetid)))
    subsetbaseconfpath = createfolder(os.path.join(subsetpath,"baseconf"))

    baseaugpath = os.path.join(selfpath, "..","..","dataset_offline","prepared",str(baseaugid))
    shutil.copy2(os.path.join(baseaugpath,"config.dict"), os.path.join(subsetbaseconfpath,"aug-config.dict") )
    shutil.copy2(os.path.join(baseaugpath, "config.txt"), os.path.join(subsetbaseconfpath, "aug-config.txt"))

    procedurespec = importlib.util.spec_from_file_location("proceduremodule", os.path.join(selfpath, "procedures",procedure))
    proceduremodule = importlib.util.module_from_spec(procedurespec)
    sys.modules["proceduremodule"] = proceduremodule
    procedurespec.loader.exec_module(proceduremodule)

    proceduremodule.main(baseaugid,subsetid,testpercent,valpercent)