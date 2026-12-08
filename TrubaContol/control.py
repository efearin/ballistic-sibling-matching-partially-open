from time import sleep

import paramiko
import time
from Im2Match.train.utils.slack import send
import pandas as pd
import numpy as np
import os, signal
import stat
import subprocess, time
import platform
import pexpect
import sys
from .vpnconnect import Vpn


class Control():
    def __init__(self, setupvpn=False):

        self.ip = "HIDDEN"
        self.username =  "HIDDEN"
        self.password =  "HIDDEM"

        self.homepath = f"/arf/home/{self.username}/balistika/"
        self.scratchpath = f"/arf/scratch/{self.username}/balistika/"

        if setupvpn:
            self.vpn = Vpn(self.ip,self.username,self.password)
            self.vpn.connect()

        self.localmachine = platform.system() # windows or ubuntu

        self.ssh = paramiko.SSHClient()
        self.connect()
        self.sftp = self.ssh.open_sftp()

    def connect(self):
        self.ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.ssh.connect(self.ip, username=self.username, password=self.password)

    def command(self, cmd):
        ssh_stdin, ssh_stdout, ssh_stderr = self.ssh.exec_command(cmd)
        return ssh_stdout.read().decode('utf-8')

    def disconnect(self):
        self.sftp.close()
        self.ssh.close()
        del self.ssh

        if "vpn" in vars(self):
            self.vpn.disconnect()
            time.sleep(2)
        send("Truba control nihayete erdi efenim")

    def send(self, local_path, remote_path, ignorepycharmfolders=True, ignores=[]):
        """

        @param local_path: relative path of local file
        @param remote_path: absolute path of remote
        @param ignores: ignore edilecek olanların listesi local file tam boy location listesi bunlar
        @return:
        """

        """Recursively transfers a folder and its contents using SFTP."""
        local_path = local_path.replace("\\", "/")
        for item in os.listdir(local_path):
            local_item = os.path.join(local_path, item).replace("\\", "/")
            remote_item = os.path.join(remote_path, item).replace("\\", "/")

            if os.path.isfile(local_item):
                self.sftp.put(local_item, remote_item)
                # print(f"Transferred file: {local_item}")
            else:
                if ignorepycharmfolders and item.startswith("__"): continue
                if local_item in ignores: continue
                self.sftp.mkdir(remote_item)  # Create remote directory if it doesn't exist
                self.send(local_item, remote_item)  # Recursively transfer subfolder

    def receive(self, remote_path, local_path, ignorepycharmfolders=True, onlymissingfiles=True):
        """

        @param remote_path: absolute path of remote
        @param local_path: relative path of local file
        @param ignorepycharmfolders:
        @return:
        """
        """Recursively transfers a folder and its contents using SFTP."""
        local_path = local_path.replace("\\", "/")
        for item in self.sftp.listdir(remote_path):
            remote_item = os.path.join(remote_path, item).replace("\\", "/")
            local_item = os.path.join(local_path, item).replace("\\", "/")

            if not stat.S_ISDIR(self.sftp.stat(remote_item).st_mode):
                if onlymissingfiles and os.path.exists(local_item): continue
                self.sftp.get(remote_item, local_item)
                # print(f"Transferred file: {remote_item}")
            else:
                if ignorepycharmfolders and item.startswith("__"): continue
                if not os.path.isdir(local_item): os.mkdir(local_item)  # Create local directory if it doesn't exist
                self.receive(remote_item, local_item)  # Recursively transfer subfolder

    def pathchck(self, path: str) -> bool:
        """check if path is navigatable in remote essential to use before any delete operation to not to delete any sensitive file
        """
        chckpath = path + "\n" if path[-1] != "/" else path[:-1] + "\n"
        if chckpath == self.command("cd " + path + "; pwd"):
            return True
        else:
            raise Exception("path is not navigatable on remote: " + path)
