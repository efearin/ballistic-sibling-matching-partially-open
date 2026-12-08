import os
from pathlib import Path
import pandas as pd


class RawPathFinder:
    #id girdiğinde sana raw folderlar içinde hangi yolda onu veriyor direkt
    #for ile her seferinde dolanmak çok uzun direkt bir pandas df oluşturup onun üzerinden lookuptable ile yapıyor bunu kullan

    def __init__(self):
        # selfpath = os.path.dirname(os.path.abspath(__file__))
        # rawpath = os.path.join(selfpath,"..","..","dataset_offline","raw")
        # rawpaths={"1000":os.path.join(rawpath,"selected_Sisters_3D_1000"),
        #           "200":os.path.join(rawpath,"random_200_sisters"),
        #           "116":os.path.join(rawpath,"Seleced_Sisters_raw_116","Seleced_Sisters_raw_9x19_116","evidence_list"),
        #           "egm":os.path.join(rawpath,"egm_20xmuaddel_Test_Set")}

        selfpath = Path(__file__).resolve()
        rawpath = selfpath.parent.parent.parent /  "dataset_offline" /"raw"
        rawpaths={"116":rawpath / "Seleced_Sisters_raw_116" / "Seleced_Sisters_raw_9x19_116" / "evidence_list", # bu ilk sırada olmalı raw olanlar var bunda öncelikle varsa bundan olanı tutsun
                  "1000": rawpath / "selected_Sisters_3D_1000",
                  "200":rawpath / "random_200_sisters",
                  "egm":rawpath / "egm_20xmuaddel_Test_Set"
                  }

        dfs=[]
        for k, v in rawpaths.items():
            df = pd.DataFrame({"caseid":pd.Series([yol.name for yol in v.iterdir() if yol.is_dir()])})
            df["path"] = str(v) + os.sep + df["caseid"].astype(str)
            df["rawfolderidentifier"] = k
            dfs.append(df)

        self.df =pd.concat(dfs).reset_index(drop=True)

    def __call__(self, caseid):
        #return self.df[self.df.caseid == caseid].path.item()
        return self.df[self.df.caseid == caseid].iloc[0].path

a= RawPathFinder()
b=5