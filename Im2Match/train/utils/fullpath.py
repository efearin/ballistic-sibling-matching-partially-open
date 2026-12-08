import os

def listdirfullpath(dir): #TODO put it in utils
    return ["/".join([dir, file]) for file in os.listdir(dir)]