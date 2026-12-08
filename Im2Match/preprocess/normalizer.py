from __future__ import annotations
from typing import TYPE_CHECKING

from typing import Union
from pathlib import Path
from Im2Match.train.utils.saveobj import saveobj, loadobj #TODO sıkıntı bu
from .utils import dict2str
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    import DataFrame as pd

class Normalizer:
    def __init__(self,):
        """
        load etsin diye path string de verebilirsin
        minmax normalizer bu normalizasyon için önce min çıkarıyo sonra maxa bölüyo 0-1 aralığında her şey
        kategorik col varsa "cat-" ile başlayacak şekilde normalize ediyor
        "_pred" ile bitenler sanki _pred yokmuş gibi normalize ediliyor ya da denormalize ediliyor pred olmayan halleri için yapılmış şeyler çünkü aslıdna
        sadece normalizeparamsda olanları normalize ediyor normalize ve denormalize metotları kalanlara ilişmiyor fit ederken call kullan direkt onu baz alıyor
        normalize ettiğinde sadece normalde out edilenleri out ediyor kalanları out etmiyor col olarak yani önemli
        denormalizede ama yoksa normalizasyon içinde olduğu gibi kalır
        datetime objesi tutuyorsa column o columdaki en eski tarihi 0 kabul edip diğerlerinin ondan kaç gün sonra olduğunu hesaplayıp en yükseğine bölüp 0-1 arasına sokuyor
        datetime denormalization categorical denormalization da mevcut
        caliber mesela categorical olsun cat-caliber-0, cat-caliber-0 gibi encode sütunları oluşturuyor
        @param inp:
        """

    def __call__(self,inp:Union[pd.DataFrame,str,dict,Path], categorical=[], donottouch=[], catencodetype="binary"):
        self.tobesavedandload = ["inpcols","donottouch","catencodetype","categoricalparams","normalizeparams","outcolorder"]

        if type(inp) == str or type(inp)==dict or isinstance(inp,Path): #TODO: bu constructer'a alınsa daha iyi sanki ya da bilemedim
            self.load(inp)
            return self
        else:
            self.inpcols=set(inp.columns)
            self.donottouch = donottouch
            self.catencodetype = catencodetype
            inp, self.categoricalparams, self.normalizeparams = self.normalizeandgetnormalizationparams(inp, categorical, donottouch, catencodetype)
            self.outcolorder = list(inp.columns)
            return inp


    @staticmethod
    def normalizeandgetnormalizationparams(df_:pd.DataFrame,categorical=[], donttouch=[], catencodetype="binary"):
        """

        Args:
            df_: normalize edilecek df
            categorical: kategorik columnlar encode edilecek cat-"col name"-0 gibi sıralı isimleri olacak columnların
            donttouch: id gibi dokunulmaması gerekenler
            catencodetype: onehot ya da binary kategorikleri

        Returns: catparams içindeki val lookup table satır indexi categorideki adı olan
                 normalizeparamsdakiler de min max normalizer için min ve div değerleri

        """
        df=df_.copy()

        #tüm değerleri column boyunca aynı olan columnları düşür
        df.drop( [x for x in df.columns if ((len(df[x].unique()) == 1) and (x not in donttouch)) ], axis=1, inplace=True)
        df.reset_index(inplace=True, drop=True)

        partialdfstoconcat=[]

        #handle categoricals
        categoricalparams = {}
        for col in categorical:
            if col in df.columns:

                df[col]=df[col].astype(str)
                cats = df[col].unique()

                if catencodetype == "binary":
                    num_bits = int(np.ceil(np.log2(len(cats))))
                    binary_encoded = [list(format(i, f'0{num_bits}b')) for i in range(len(cats))]
                    catconvertdf = pd.DataFrame(binary_encoded, index=cats)
                    catconvertdf.columns = ["cat-" + col + "-" + str(x) for x in range(len(catconvertdf.columns))]

                elif catencodetype == "onehot":
                    catconvertdf = pd.DataFrame(np.eye(len(cats), dtype=int) , index=cats)
                    catconvertdf.columns=["cat-"+col+"-"+str(x) for x in range(len(catconvertdf.columns))]

                categoricalparams[col]=catconvertdf
                partialdfstoconcat.append(Normalizer._catnormmap(df[col], catconvertdf))
                df.drop(col, axis=1, inplace=True)

        #handle non-categoricals
        normalizeparams = {}
        for col in [x for x in list(df.columns) if  not x in donttouch]:  # categorical columnları dışarda bırak
            if col in df.columns:
                minusval = df[col].min()

                if pd.api.types.is_datetime64_any_dtype(df[col]):df[col] = (df[col] - minusval).dt.days
                else:df[col] = df[col] - minusval

                divval = df[col].max()
                df[col] = df[col] / divval

                normalizeparams.update({col: {"minus":minusval, "div": divval}})

        partialdfstoconcat.append(df)
        df = pd.concat(partialdfstoconcat,axis=1)
        return df, categoricalparams, normalizeparams

    @staticmethod
    def _catnormmap(series, lookup_df):
        # Her bir kategoriyi lookup tablodan sütunlara genişlet
        expanded_df = series.apply(lambda x: lookup_df.loc[x])
        return expanded_df

    @staticmethod
    def _catdenormmap(row, lookup_df):
        # Her bir kategoriyi lookup tablodan sütunlara genişlet
        return lookup_df[(lookup_df == row).all(axis=1)].index.tolist()[0]

    def normalize(self,inp_:pd.DataFrame):

        inp=inp_.copy()

        partialdfstoconcat = []
        for col, val in self.categoricalparams.items():
            if col in inp.columns:
                inp[col] = inp[col].astype(str)
                partialdfstoconcat.append(Normalizer._catnormmap(inp[col], val))
                inp.drop(col, axis=1, inplace=True)

        for col, val in self.normalizeparams.items():
            if col in inp.columns:
                if pd.api.types.is_datetime64_any_dtype(inp[col]):
                    inp[col] = (inp[col] - val["minus"]).dt.days/val["div"]
                else:
                    inp[col] = (inp[col]-val["minus"])/val["div"]

        partialdfstoconcat.append(inp)

        return pd.concat(partialdfstoconcat, axis=1).reset_index(drop=True)[self.outcolorder]

    @staticmethod
    def denormalizecol(col,param):
        col = col * param["div"]
        if isinstance(param["minus"], pd.Timestamp):
            return param["minus"] + pd.to_timedelta(col, unit='d')
        else:
            return (col* param["div"]) + param["minus"]



    def denormalize(self,inp_:pd.DataFrame):

        inp=inp_.copy()
        inpcols = inp.columns

        catdf = []
        for col, val in self.categoricalparams.items():
            if set(val.columns).issubset(set(inp.columns)):
                org = inp.apply(lambda row: self._catdenormmap(row[val.columns], val), axis=1)
                org.name=col
                catdf.append(org)
                inp.drop(val.columns, axis=1, inplace=True)
            if set([x+"_pred" for x in val.columns]).issubset(set(inp.columns)):
                tmpval = val.copy()
                tmpval.columns = [col + '_suffix' for col in tmpval.columns]
                org = inp.apply(lambda row: self._catdenormmap(row[tmpval.columns], tmpval), axis=1)
                org.name=col+"_pred"
                catdf.append(org)
                inp.drop([x+"_pred" for x in val.columns], axis=1, inplace=True)
        catdf = pd.concat(catdf, axis=1).reset_index(drop=True)

        for col, val in self.normalizeparams.items():

            if col in inpcols : inp[col] = self.denormalizecol(inp[col],val)
            if col+"_pred" in inpcols: inp[ col+"_pred" ] = self.denormalizecol(inp[ col+"_pred" ],val)

        return pd.concat([inp, catdf], axis=1)

    def save(self,path):
        path=str(path)
        confdict= self.getsavedict()
        saveobj(confdict , path)
        #txt olarak da
        with open( ".".join(path.split(".")[:-1])+".txt" , 'w') as file:
            file.write(dict2str(confdict))

    def getsavedict(self):
        return {x: vars(self)[x] for x in self.tobesavedandload}

    def load(self,pathordict):
        if isinstance(pathordict,Path): pathordict=str(pathordict)
        if type(pathordict)==str: pathordict=loadobj(pathordict)
        for key, value in pathordict.items(): setattr(self, key, value)
