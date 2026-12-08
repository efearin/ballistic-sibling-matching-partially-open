import pandas as pd
import numpy as np
from typing import Union, List
import warnings


class Log():
    def __init__(self, cols=None, primary=None,currentprimary=0,loadfrom=None):
        """
        loadfrom varsa primary dışındakiler anlamsız
        :param cols:
        :param primary: should be one of cols
        """

        #addnewline yaparken salak uyarılar verip duruyor ondan bu
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            message=r".*DataFrame concatenation with empty or all-NA entries.*",
        )

        if primary is None: self.primary = 'epoch'
        if loadfrom is None:
            if cols is None:
                cols = ['epoch','trainloss', 'valloss','testloss']
            self.currentprimary=currentprimary
            self.df = pd.DataFrame(columns=cols)

        else:
            self.df=pd.read_csv(loadfrom)
            self.currentprimary=int(self.df.iloc[-1][self.primary]+1)

    def __len__(self):
        return len(self.df)

    def nextprimary(self):
        self.currentprimary+=1

    def add(self,*args,**kwargs):
        """
        kwarg olarak da verilebilir ya da arg olarak tek bir dict de verilebilir  !!
        şayer primary de verilmişse current primary ne olursa olsun o primarye eklenir ama current primary değişmez
        işlem bittiğinde yine current primary ne ise primarysiz verilen inpler ona eklenir
        :param args:
        :param kwargs:
        :return:
        """
        inp = merge2dict(args[0] if len(args)!=0 else {} ,kwargs)

        if self.primary in inp: #current primary de input olarak verilmişse aklında tut kaldığın yeri güncellemeyi yap sonra geri current primarye çevir
            memorisedcurrentprimary=self.currentprimary
            self.currentprimary=inp[self.primary]

        if self.df[self.primary].isin([self.currentprimary]).sum(): #epoch already in epochstatdf
            alreadindict= self.df[self.df[self.primary]==self.currentprimary].iloc[0].to_dict()
            self.df = self.df[~(self.df[self.primary]==self.currentprimary)]
            self.df = pd.concat([self.df,pd.DataFrame(merge2dict(alreadindict, inp),index=[0]).astype(self.df.dtypes)])
            #self.epochstatdf = self.epochstatdf.append(merge2dict(alreadindict, inp), ignore_index=True)
            #self.epochstatdf[self.epochstatdf.epoch==self.currentepoch]=pd.Series(merge2dict(alreadindict,inp))
        else:
            self.addnewline(merge2dict({self.primary:self.currentprimary},inp))

        if self.primary in inp:self.currentprimary=memorisedcurrentprimary #current primaryi geri yükle

        self.df.reset_index(drop=True,inplace=True)

    def getcurrent(self,x: Union[str, List[str]]):
        """ şu anki prinaryde yeni en son eklenmekte olan line'daki x değerini döndür liste ise liste olarak döndür
        """
        return self.df.iloc[-1][x].tolist()

    def save(self,path):
        self.df.to_csv(path,index=False)

    def addnewline(self, inp: dict):

        # self.df.loc[len(self.df)] = [inp[col] if col in inp else np.nan for col in self.df.columns]
        # self.df.loc[len(self.df)] = [inp[col] if col in inp else np.NaN for col in self.df.columns]

        row_data = [inp.get(col, np.nan) for col in self.df.columns]
        if self.df.empty:
            # Boşken concat tetiklememek için doğrudan oluşturuyoruz:
            self.df = pd.DataFrame([row_data], columns=self.df.columns)
        else:
            # Sonraki satırlarda normal indeks genişletme (enlargement) kullanılır:
            self.df.loc[len(self.df)] = row_data


def merge2dict(old:dict,update:dict):
    return {key: update[key] if key in update else old[key] for key in set(old).union(set(update))}
