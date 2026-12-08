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



class Vpn():
    """
    sadece windows için. bat fileları kullanıyor linux için de yaz
    """

    def __init__(self,ip,username,password) -> None:
        self.ip = ip
        self.username = username
        self.password = password

    def connect(self):

        self.localmachine = platform.system()  # windows or ubuntu
        self.selfpath = os.path.dirname(os.path.abspath(__file__))

        if self.localmachine == "Windows":
            subprocess.call([r'TrubaControl\vpnconnection\TRUBA-vpnconnect.bat'])
            time.sleep(15)
        elif self.localmachine == "Linux":
            #wsl mi onu kontrol et
            if 'WSL_DISTRO_NAME' in os.environ or "microsoft" in platform.uname().release.lower(): #wsl içindesin
                self.openvpnpath =  "/mnt/c/Program Files/OpenVPN/bin/openvpn-gui.exe"
                # --connect parametresi config dosyasını Windows'taki varsayılan klasörde arar
                process = subprocess.Popen([self.openvpnpath, "--connect", "TRUBA-genel"],
                                 stdin=subprocess.DEVNULL,   # Girdi yok
                                 stdout=subprocess.DEVNULL,  # Çıktı yok
                                 stderr=subprocess.DEVNULL)  # Hata mesajı yok
                sleep(10)
                del process

            else: #pure ubuntu içindesin
                ovpn_path = os.path.join(self.selfpath,"vpnconnection", "TRUBA-genel.ovpn")
                cmd = f"openvpn --config {ovpn_path}"
                self.child = pexpect.spawn(cmd, encoding="utf-8", timeout=None)

                # Ctrl+C’yi OpenVPN’e ilet
                def handle_sigint(signum, frame):
                    try:
                        self.child.sendintr()
                    except Exception:
                        pass

                signal.signal(signal.SIGINT, handle_sigint)

                # Tüm çıktıyı ekrana akıt
                self.child.logfile = sys.stdout

                # İlk auth döngüsünde doldur; yeniden bağlanmalarda tekrar yakalar
                patterns = [
                    r'Enter Auth Username:\s*',
                    r'Username:\s*',
                    r'ENTER USERNAME:\s*',
                    r'Enter Auth Password:\s*',
                    r'Password:\s*',
                    r'ENTER PASSWORD:\s*',
                    pexpect.EOF,
                ]

                while True:
                    idx = self.child.expect(patterns)
                    if idx in (0, 1, 2):  # Username
                        self.child.sendline(username)
                    elif idx in (3, 4, 5):  # Password
                        self.child.sendline(password)
                    elif idx == 6:  # EOF
                        break

                self.child.close()
                sys.exit(self.child.exitstatus if self.child.exitstatus is not None else 0)

    def disconnect(self,timeout=10):
        if self.localmachine == "Windows":
            subprocess.call([r'ControlTrubaFiles\TRUBA-vpndisconnect.bat'])
        elif self.localmachine == "Linux":
            if 'WSL_DISTRO_NAME' in os.environ or "microsoft" in platform.uname().release.lower(): #wsl içindesin
                subprocess.Popen(
                    [self.openvpnpath, "--command", "disconnect_all"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
            else:

                """
                OpenVPN bağlantısını düzgün kapatır.
                1) child.sendintr() => SIGINT (Ctrl+C) gönderir
                2) timeout kadar EOF bekler
                3) hâlâ çalışıyorsa os.kill(pid, SIGTERM)
                """
                if self.child is None:
                    print("disconnect: openvpn süreci bulunamadı (child None).")
                    return

                # Eğer zaten kapandıysa temizle
                if self.child.closed or self.child.exitstatus is not None:
                    print("disconnect: süreç zaten sonlanmış.")
                    try:
                        self.child.close(force=True)
                    except Exception:
                        pass
                    child = None
                    return

                try:
                    # 1) Ctrl+C gönder (pexpect API)
                    self.child.sendintr()
                except Exception as e:
                    print("disconnect: sendintr hatası:", e)

                # 2) EOF bekle
                try:
                    self.child.expect(pexpect.EOF, timeout=timeout)
                except Exception:
                    # zaman aşımı veya başka hata -> zorla kapat
                    pass

                # 3) Eğer hâlâ çalışıyorsa PID ile SIGTERM
                try:
                    pid = self.child.pid
                    if pid and self.child.exitstatus is None:
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except Exception:
                            pass
                except Exception as e:
                    print("disconnect: pid kontrolünde hata:", e)

                # Temizlik
                try:
                    self.child.close(force=True)
                except Exception:
                    pass
                child = None
                print("disconnect: tamam.")