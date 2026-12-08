from __future__ import annotations
from types import SimpleNamespace
#from ..config import *
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    pass



"""
used mainly to get output string of conf files
"""

def getnamespacestr(val,key="conf",numtabs=0,originalval=None):
    """
    conf can only include simplenamespace or simple variables like int float or string
    if you have a dictionary it will be seen as a single line using str format of dictionary itself
    :param val:
    :param key: recursive atanacak başta conf
    :param numtabs: recursive atanacak yollama buna bir şey
    :originalval: recursive aranacak yollama buna bir şey
    :return:
    """
    if originalval is None:
        originalval = val

    #if isinstance(val,Config): # #conf file inp olarak verilmiş içindekilerle kendini çağır ve onu dön
    if val.__class__.__name__=="Config":
        return getnamespacestr(SimpleNamespace(**vars(val)),originalval=originalval)

    string="".join(["\t" for x in range(numtabs)])+key

    #if isinstance(val, SimpleNamespace) or issubclass(type(val),Conf) :
    if isinstance(val, SimpleNamespace) or issubclass(val.__class__,originalval.__class__.__bases__[0]):
        string+="\n"
        for key, val in val.__dict__.items():
            string+=getnamespacestr(val,key,numtabs+1,originalval=originalval)

    else:
        string +=": " +str(val)+"\n"
    return string