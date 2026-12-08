"""
hazır ama kullanılmıyor
"""

import pickle

class ConfigOuter:
    def __init__(self,obj):
        self.obj = obj

    def __call__(self,listofvarsasconf,path):

        with open(path +"config.txt", 'w') as file:
            # Listeyi satır satır dosyaya yaz
            for var in listofvarsasconf:
                if var in vars(self): file.write(var + ": " + str(vars(self)[var]) + '\n')

        with open(path +"config.dict", 'wb') as file:
            pickle.dump({var: vars(self)[var] for var in listofvarsasconf if var in vars(self)}, file)
        ##end