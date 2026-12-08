import pickle
from pathlib import Path
from typing import Union

"""
pickle read and load any object so do not write object specific load and save method
"""

def saveobj(obj, path: Union[str, Path] ):
    if isinstance(path,Path):path=str(path)
    with open(path, 'wb') as file:
        pickle.dump(obj, file)
def loadobj(path: Union[str, Path]):
    if isinstance(path, Path): path = str(path)
    with open(path, 'rb') as file:
        obj=pickle.load(file)
    return obj