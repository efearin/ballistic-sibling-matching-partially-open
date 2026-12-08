from __future__ import annotations
import os
from typing import TYPE_CHECKING
from types import SimpleNamespace
from .config  import Config,FolderConf
import shutil

if TYPE_CHECKING:
    pass


class Folder:
    def __init__(self,conf:FolderConf):

        self.runroot=conf.root

        self.data=self.runroot+'data/'
        self.model=self.runroot+'model/'
        self.visual=self.runroot+'visual/'
        self.result=self.runroot+'result/'
        self.outputs = self.runroot+'outputs/'
        self.baseconfs = self.runroot+"baseconfs/"

        self.createfolders()


    def createfolders(self):
        for path in vars(self).values():
            createfolder(path)


def createfolder(path):
    if not os.path.exists(path): os.makedirs(path,exist_ok=True)
    return path


def deletefolder (path):
    if os.path.exists(path): shutil.rmtree(path)