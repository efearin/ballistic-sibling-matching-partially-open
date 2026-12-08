from fabric import Connection
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from time import sleep
#NEW


def getsshclientbyaddr(addr:str):
    user, ip = addr.split('@')
    password = "HIDDEN"
    key_filename = "HIDDEN" if addr == "HIDDEN" else None
    return getsshclient(ip,user,port=22,password=password,key_filename=key_filename)

def getsshclient(host, user, port=22, password=None, key_filename=None):
    if key_filename:
        ssh = Connection(host=host, user=user, port=port,
                         connect_kwargs={"key_filename": key_filename, "passphrase": password, }, connect_timeout=0.5, )
    else:
        ssh = Connection(host=host, user=user, port=port,
                         connect_kwargs={"password": password, "look_for_keys": False, }, connect_timeout=0.5, )
    return ssh

def getignores(addrorconn,dir):
    """

    :param addrorconn: ssh connection da olabilir addr'de olabilir string tipinde "HIDDEN@HIDDEN" gibi
    :param dir:
    :return:
    """
    filename = dir+'/clab_ignore' #her proje klasörünün altında bu isimle file saklanıyor
    remoteconnect = getsshclientbyaddr(addrorconn) if type(addrorconn)==str else addrorconn
    try:
        ignores = remoteconnect.run(f"cat {filename}", hide=True).stdout.splitlines()
        returnlist= [dir+"/"+ignore.strip() for ignore in ignores]
    except:
        returnlist= []
    if type(addrorconn)==str: remoteconnect.close()
    return returnlist

def download(conn,remote_path,local_path,ignores=[]):
    isfolder = conn.run(f'if [ -d {remote_path} ]; then echo "dir"; else echo "file"; fi', hide=True).stdout.strip() == "dir"
    if isfolder:
        downloaddirectory(conn,remote_path,local_path,ignores)
    else:
        downloadfile(conn,remote_path,local_path)
    return isfolder

def upload(conn:Connection,local_path,remote_path,isfolder):
    if isfolder:
        uploaddirectory(conn,local_path,remote_path)
    else:
        uploadfile(conn,local_path, "/".join(remote_path.split("/")[:-1]) )
        #uploadfile(conn,local_path, remote_path )

def downloadfile(conn:Connection, remote_path,local_path):
    conn.get(remote_path, local_path+remote_path)

def uploadfile(conn:Connection, local_path,remote_path):
    # if not conn.run(f"test -d {remote_path.rsplit('/', 1)[0]}", warn=True).ok:
    #     conn.run(f"mkdir -p {remote_path.rsplit('/', 1)[0]}")
    if not conn.run(f"test -d {remote_path}", warn=True).ok:
        conn.run(f"mkdir -p {remote_path}")
    conn.put(local_path, remote_path)

def downloaddirectory(conn:Connection, remote_path, local_path, ignores=[]):
    """directory sadece"""

    for item in conn.run(f'ls -A {remote_path}', hide=True).stdout.splitlines():

        remote_item_path = f"{remote_path}/{item}"
        local_item_path = os.path.join(local_path, item)

        # Uzak dosyanın tipini kontrol et
        if conn.run(f'if [ -d {remote_item_path} ]; then echo "dir"; else echo "file"; fi',
                    hide=True).stdout.strip() == "dir":
            # ignoresiçindeyse klasör es geç
            if remote_item_path + "/" in ignores: continue
            # Eğer dizinse, yerelde yeni bir klasör oluştur
            os.makedirs(local_item_path, exist_ok=True)
            # Dizin için recursive olarak bu fonksiyonu tekrar çağır
            downloaddirectory(conn, remote_item_path, local_item_path, ignores)
        else:
            # file ignores içindeyse es geç
            if remote_item_path in ignores: continue
            # Eğer dosya ise, uzak dosyayı al
            conn.get(remote_item_path, local_item_path)

def uploaddirectory(conn:Connection, local_path, remote_path):
    """directory sadece"""

    # Yerel dizindeki her şeyi listele
    for item in os.listdir(local_path):
        print(f"in uploaddir localpath listdir item {item}")
        local_item_path = os.path.join(local_path, item)
        remote_item_path = f"{remote_path}/{item}"

        # Yerel dosyanın tipini kontrol et
        if os.path.isdir(local_item_path):
            # Eğer dizinse, uzak dizinde yeni bir klasör oluştur
            conn.run(f'mkdir -p {remote_item_path}')
            # Dizin için recursive olarak bu fonksiyonu tekrar çağır
            uploaddirectory(conn, local_item_path, remote_item_path)
        else:
            # Eğer dosya ise, yerel dosyayı uzak dosyaya yükle
            conn.put(local_item_path, remote_item_path)


def cleantmpfolder():
    if os.path.isdir("tmp/"):
        shutil.rmtree("tmp/")
        os.makedirs("tmp/")

def getallpossibleaddrs():

    return [   "HIDDEN@HIDDEN",
               "HIDDEN@HIDDEN",
               ]


def getalives():
    alladdrs =  getallpossibleaddrs()
    alives=[]

    def check_alive(addr):
        try:
            c = getsshclientbyaddr(addr)
            c.open()
            alives.append(addr)
            c.close()
        except: pass

    with ThreadPoolExecutor(max_workers=10) as executor:
        executor.map(check_alive, alladdrs)

    # for addr in alladdrs:
    #     try:
    #         c = getsshclientbyaddr(addr)
    #         c.open()  # Bağlantıyı aç
    #         alives.append(addr)
    #         c.close()
    #     except: pass

    print(f"{len(alives)} machines are alive: {alives}")
    return alives

def lab2labs (fromaddr:str,folders:list[str] | str, toaddrs: list[str] | None =None):
    """

    :param fromaddr: "HIDDEN@HIDDEN"
    :param folders: ["balistika/data_offline/raw/"] folders da olabilir files da olabilir file folder karışımı da olabilir
    :param toaddrs: [       "HIDDEN@HIDDEN",
                            "HIDDEN@HIDDEN",
                            "HIDDEN@HIDDEN",]
    :return:
    """
    if toaddrs is None: toaddrs = getalives()
    if fromaddr in toaddrs: toaddrs.remove(fromaddr)
    if type(folders)==str: folders=[folders]

    for folder in folders:
        cleantmpfolder()

        fromconnect = getsshclientbyaddr(fromaddr)
        isfolder = download(fromconnect, folder, "tmp/")
        fromconnect.close()
        print(f"{folder} download from {fromaddr.split('@')[0]} has done")

        for idx, toaddr in enumerate(toaddrs):

            print(f"{folder} upload to {toaddr} has started")

            labconnect = getsshclientbyaddr(toaddr)

            r = labconnect.run(f'test -e {folder}', warn=True)

            if isfolder:
                if r.failed:
                    labconnect.run(f'mkdir -p {folder}')
                else:
                    labconnect.run(f'rm -rf {folder}/*')
                upload(labconnect, "tmp/" , folder, isfolder)

            else:
                if not r.failed:
                    labconnect.run(f'rm -rf {folder}')
                upload(labconnect, "tmp/"+folder, folder,isfolder)
            labconnect.close()

            print(f"{folder} upload to {toaddr} has done")

    cleantmpfolder()

def clearresultsinlab(clear: list[int]):
    """
        clear = [40] #reults içindekiler bunlar int olarak verebilirsin boş ise tamamını siliyor [] ise yani
    :param clear:
    :return:
    """
    labresultspath="balistika/results/"
    labaddrs = getalives()

    for idx, labaddr in enumerate(labaddrs):
        labconnect =getsshclientbyaddr(labaddr)
        if clear:
            for c in clear:
                labconnect.run(f'rm -rf {labresultspath}{c}/')
        else:
            labconnect.run(f'rm -rf {labresultspath}*')
        labconnect.close()

def hometolab(remotedirs=list[str], labdirs=list[str],labaddrs: list[str] | None=None):
    """

    :param remotedirs: ["PycharmProjects/balistika/requirements.txt"
                        'PycharmProjects/balistika/Im2Match_distributed',
                        'PycharmProjects/balistika/Im2Match']

                        list of folders da olabilir list of files da

    :param labdirs: ["balistika/requirements.txt",  # remotedirs ile match etmeli 0. folder 0. folder'a gidecek şeklinde
                    "balistika/Im2Match_distributed",
                    "balistika/Im2Match"]

                    list of folders da olabilir files da karışık verilebilir

    :param labaddrs: list of strings as addrs ["HIDDEN@HIDDEN","HIDDEN@HIDDEN"]
    :return:
    """


    labaddrs = getalives() if labaddrs is None else labaddrs

    for remotedir, labdir in zip(remotedirs, labdirs):

        cleantmpfolder()  # lokaldeki tmp klasörünü temizle
        homeconnect = getsshclientbyaddr("HIDDEN@HIDDEN")
        ignores = getignores(homeconnect, remotedir)  # ignore edilecekleri al
        #downloaddirectory(homeconnect, remotedir, "tmp/", ignores)
        isfolder = download(homeconnect, remotedir, "tmp/",ignores)
        homeconnect.close()
        print(f"{remotedir} download from home ubuntu to computer has done")

        for idx, labaddr in enumerate(labaddrs):

            print(f"upload to {labaddr} has started")

            # lab bilgisayarına bağlan
            labconnect = getsshclientbyaddr(labaddr)
            # end

            r = labconnect.run(f'test -e {labdir}', warn=True)

            if isfolder:
                # folder var mı kontrol et yoksa oluştur varsa içini boşalt önce
                if r.failed:
                    labconnect.run(f'mkdir -p {labdir}')
                else:
                    labconnect.run(f'rm -rf {labdir}/*')
                # end

                # dosyaları lab bigisayarına yükle
                #uploaddirectory(labconnect, "tmp/", labdir)
                upload(labconnect,"tmp/",labdir,isfolder)
                # end
            else:
                if not r.failed:
                    labconnect.run(f'rm -rf {labdir}')
                upload(labconnect, "tmp/"+remotedir, labdir,isfolder)

            labconnect.close()
            print(f"{labdir} upload to {labaddr} has done")

    cleantmpfolder()

def killallrunning(labs:list[str] | list[Connection] | None=None):
    """

    :param labs: [ssh connections] da olabilir ["HIDDEN@HIDDEN"] gibi addr de olabilir None ise sshleri kendisi oluşturup işletip kapatır tüm alivelarda
    :return:
    """
    if labs is None:labs = getalives()
    elif type(labs) != list: labs = [labs]

    labsareconnections=True if isinstance(labs[0],Connection) else False

    for lab in labs:
        labconnect = lab if labsareconnections else  getsshclientbyaddr(lab)

        # tüm preprocess train ve usetrainedmodel işlerini temizle
        labconnect.sudo("ps aux | grep 'python .*preprocess.py' | grep -v grep | awk '{print $2}' | xargs kill -9",
                        hide=True, warn=True, pty=True, password="HIDDEN")
        labconnect.sudo("ps aux | grep 'python .*train.py' | grep -v grep | awk '{print $2}' | xargs kill -9",
                        hide=True, warn=True, pty=True, password="HIDDEN")
        labconnect.sudo("ps aux | grep 'python .*usetrainedmodel.py' | grep -v grep | awk '{print $2}' | xargs kill -9",
                        hide=True, warn=True, pty=True, password="HIDDEN")

        labconnect.run("ps aux | grep 'python .*preprocess.py' | grep -v grep | awk '{print $2}'", hide=False) #| xargs echo
        labconnect.run("ps aux | grep 'python .*train.py' | grep -v grep | awk '{print $2}'", hide=False)
        labconnect.run("ps aux | grep 'python .*usetrainedmodel.py' | grep -v grep | awk '{print $2}'", hide=False)

        #torchrun çalışıyorsa temizle
        labconnect.sudo("pkill -f torchrun", hide=True, warn=True, pty=True, password="HIDDEN")

        #rdzv portu 29400 ve nccl port aralığındaki tüm işleri temizle
        labconnect.sudo("lsof -t -i :29400 | xargs sudo kill", hide=True, warn=True, pty=True, password="HIDDEN")
        labconnect.sudo("lsof -t -i :12350-12400 | xargs sudo kill", hide=True, warn=True, pty=True, password="HIDDEN")

        print(f"all runnings killed at {lab}")
        if not labsareconnections: labconnect.close()

def listallrunningjobs(labs: str | list[str] | list[Connection] | None=None):
    if type(labs) == str: labs = [labs]
    if labs is None: labs = getalives()
    labsareconnections = True if isinstance(labs[0], Connection) else False
    for lab in labs:
        labconnect = lab if labsareconnections else getsshclientbyaddr(lab)
        print(lab)
        print("\t"+labconnect.sudo("ps aux | grep 'python .*preprocess.py' | grep -v grep", hide=True, warn=True, pty=True, password="HIDDEN").stdout)
        print("\t"+labconnect.sudo("ps aux | grep 'python .*train.py' | grep -v grep", hide=True, warn=True, pty=True,password="HIDDEN").stdout)
        print("\t"+labconnect.sudo("ps aux | grep 'python .*usetrainedmodel.py' | grep -v grep", hide=True, warn=True, pty=True,password="HIDDEN").stdout)
        if not labsareconnections: labconnect.close()

def startxinyatz(x:str,y:str,z:str | list[str], args="",killallbeforestart=True):
    """

    :param x: "train.py", "preprocess.py" etc
    :param y: "balistika/Im2Match"
    :param z: "HIDDEN@HIDDEN" ya da ["HIDDEN@HIDDEN", "HIDDEN@HIDDEN"]
    :param args: "--name "Alice" --country "Turkey"" gibi argslar verilecek olan
    :return:
    """

    if type(z)==list:
        threads = []

        for singlez in z:
            thread = threading.Thread(target=startxinyatz, args=(x, y,singlez))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

    else:
        if killallbeforestart: killallrunning(z)
        labconnect = getsshclientbyaddr(z)
        try:
            with labconnect.cd(y):
                print(f"{x} about to start at {z}")
                labconnect.run(f"chmod u+x ./"+x) #executable hale getir user tarafından
                #labconnect.run( f"eval \"$(~/anaconda3/bin/conda shell.bash hook)\" && conda activate base && python {x} > output.txt 2> error.txt &")
                labconnect.run(f"~/anaconda3/bin/conda run -n base python {x} {args} > output.txt 2> error.txt &",hide=True, warn=True, pty=False)
        finally:
            labconnect.close()

def startdistributed(labaddrs:list[str] | None=None):
    """

    :param labaddrs: None ise alive olan tümünü alır listenin ilk sırasındaki rdzv addr her zaman port 29400 de rdzv port hard coded olarak
    :return:
    """

    def consolerun(labaddr, command, indir=None):
        # lab bilgisayarına bağlan
        labconnect = getsshclientbyaddr(labaddr)
        # end

        command = (#"export NCCL_SOCKET_IFNAME=eth0 && " #ipv4 force
                   #"export NCCL_FORCE_TCP=1 && " #ipv4 force
                   #"export NCCL_PORT=12350 && " #ncll aralığında olmalı
                   # "export MASTER_ADDR=HIDDEN && "
                   # "export MASTER_PORT=29400 && "
                   #"export TP_SOCKET_IFNAME=eth0 && "
                   #"export NCCL_PORT_RANGE=12300-12400 && "
                   "export NCCL_DEBUG=TRACE && "
                   "export NCLL_DEBUG=INFO && "
                   "export TORCH_CPP_LOG_LEVEL=INFO && "
                   "export TORCH_DISTRIBUTED_TIMEOUT=10 && "
                   "export TORCH_DISTRIBUTED_DEBUG=INFO && ") + command

        if indir:
            # torchrun'ı makinada başlat
            with labconnect.cd(indir):
                print(f"{labaddr} {command}")
                labconnect.run(command, hide=True)
            # end
        else:
            labconnect.run(command, hide=True)


    labaddrs = getalives() if labaddrs is None else labaddrs

    # torchruncommand = (f"eval \"$(~/anaconda3/bin/conda shell.bash hook)\" && "
    #                    f"conda activate base && "
    #                    f"torchrun --nnodes={len(labaddrs)} --nproc-per-node=1 --node-rank=<rank> --rdzv-id=456 --rdzv-backend=static --rdzv-endpoint=<rdzvaddr>:<rdzvport>  train.py  > output.txt 2> error.txt")  # --node_rank=<noderank> #--masteraddr=<masteraddr>:12355

    torchruncommand = (f"eval \"$(~/anaconda3/bin/conda shell.bash hook)\" && "
                       f"conda activate base && "
                       f"torchrun --nnodes={len(labaddrs)} --nproc-per-node=1 --node-rank=<rank> --rdzv-id=456 --rdzv-backend=static --rdzv-endpoint=<rdzvaddr>:<rdzvport>  train.py  > output.txt 2> error.txt")  # --node_rank=<noderank> #--masteraddr=<masteraddr>:12355


    rdzvport = "12350"
    torchruncommand=torchruncommand.replace("<rdzvaddr>", labaddrs[0].split('@')[1])
    torchruncommand = torchruncommand.replace("<rdzvport>", str(rdzvport))
    labdir = "balistika/Im2Match_distributed"

    print(f"rdzvmachine is: {labaddrs[0]}")

    threads = []
    #torchrun ile işlemleri başlat
    #for idx in range(len(labaddrs) - 1, -1, -1):
    for idx in range(len(labaddrs)):
        labaddr = labaddrs[idx]
        command = torchruncommand.replace("<rank>", str(idx))
        #print(f"{labaddr}")
        #print(f"{labaddr} {command}")
        thread = threading.Thread(target=consolerun, args=(labaddr, command,labdir))
        threads.append(thread)
        thread.start()
        sleep(0.5)

    for thread in threads:
        thread.join()

def startdistributed_limitedport_wsl(labaddrs:list[str] | None=None):
    """

    :param labaddrs: None ise alive olan tümünü alır listenin ilk sırasındaki rdzv addr her zaman port 29400 de rdzv port hard coded olarak
    :return:
    """

    def updatehostsandportrangefiles(labaddr, hostfile):
        labconnect = getsshclientbyaddr(labaddr)

        # önceden kalan torchrunlar varsa öldür portu kullanan app varsa öldür
        killallrunning([labconnect])
        # end

        #host file'ı düzenle
        hostfiletopush=hostfile.replace('<selfip>', labaddr.split('@')[1])
        hostfiletopush=hostfiletopush.replace('<selfname>', labaddr.split('@')[0])
        ##
        labconnect.run(f"echo '{hostfiletopush}' > /tmp/hosts_temp", hide=True, warn=True)
        labconnect.sudo("mv /tmp/hosts_temp /etc/hosts", hide=True, warn=True, password="HIDDEN")
        labconnect.sudo("rm -f /tmp/hosts_temp", hide=True, warn=True, password="HIDDEN")
        ##
        labconnect.sudo("service nscd restart", hide=False, warn=True, pty=True, password="HIDDEN")
        #end

        #port range belirle
        ##
        labconnect.run(f"echo 'net.ipv4.ip_local_port_range = 12300 12400\n"
                       #f"net.ipv6.conf.all.disable_ipv6 = 1' " #ipv6 kapat
                       #f"net.ipv6.conf.default.disable_ipv6 = 1\n" #ipv6 kapat
                       #f"net.ipv6.conf.lo.disable_ipv6 = 1"
                       f" > /tmp/sysctl.conf_temp\n" #ipv6 kapat
                       ,hide=True, warn=True)
        labconnect.sudo("mv /tmp/sysctl.conf_temp /etc/sysctl.conf", hide=True, warn=True, password="HIDDEN")
        labconnect.sudo("rm -f /tmp/sysctl.conf_temp", hide=True, warn=True, password="HIDDEN")
        ##
        labconnect.sudo("sysctl -p", hide=False, warn=True, pty=True, password="HIDDEN")
        #end

        labconnect.close()

    def consolerun(labaddr, command, indir=None):
        # lab bilgisayarına bağlan
        labconnect = getsshclientbyaddr(labaddr)
        # end

        command = (#"export NCCL_SOCKET_IFNAME=eth0 && " #ipv4 force
                   #"export NCCL_FORCE_TCP=1 && " #ipv4 force
                   #"export NCCL_PORT=12350 && " #ncll aralığında olmalı
                   # "export MASTER_ADDR=HIDDEN && "
                   # "export MASTER_PORT=29400 && "
                   #"export TP_SOCKET_IFNAME=eth0 && "
                   "export NCCL_PORT_RANGE=12300-12400 && "
                   "export NCCL_DEBUG=TRACE && "
                   "export NCLL_DEBUG=INFO && "
                   "export TORCH_CPP_LOG_LEVEL=INFO && "
                   "export TORCH_DISTRIBUTED_TIMEOUT=10 && "
                   "export TORCH_DISTRIBUTED_DEBUG=INFO && ") + command

        if indir:
            # torchrun'ı makinada başlat
            with labconnect.cd(indir):
                print(f"{labaddr} {command}")
                labconnect.run(command, hide=True)
            # end
        else:
            labconnect.run(command, hide=True)

        print(f"{labaddr} started")

    labaddrs = getalives() if labaddrs is None else labaddrs

    hostfile=("127.0.0.1\tlocalhost\t<selfip>\n"
              "127.0.1.1\t<selfname>.\t<selfname>\n"
              "<allmachineips>\n\n"
              "::1\tip6-localhost\tip6-loopback\n"
              "fe00::0\tip6-localnet\n"
              "ff00::0\tip6-mcastprefix\n"
              "ff02::1\tip6-allnodes\n"
              "ff02::2\tip6-allrouters")

    torchruncommand = (f"eval \"$(~/anaconda3/bin/conda shell.bash hook)\" && "
                       f"conda activate base && "
                       f"torchrun --nnodes={len(labaddrs)} --nproc-per-node=1 --node-rank=<rank> --rdzv-id=456 --rdzv-backend=static --rdzv-endpoint=<rdzvaddr>:<rdzvport>  train.py  > output.txt 2> error.txt")  # --node_rank=<noderank> #--masteraddr=<masteraddr>:12355


    hostfile=hostfile.replace("<allmachineips>", "\n".join([ x.split('@')[1]+"\t"+ x.split('@')[0] for x in labaddrs ]))

    rdzvport = "12350"
    torchruncommand=torchruncommand.replace("<rdzvaddr>", labaddrs[0].split('@')[1])
    torchruncommand = torchruncommand.replace("<rdzvport>", str(rdzvport))
    labdir = "balistika/Im2Match_distributed"

    print("prepare machines started")
    for labaddr in labaddrs:
        updatehostsandportrangefiles(labaddr, hostfile)
        print(f"{labaddr} updated")

    print(f"rdzvmachine is: {labaddrs[0]}")

    threads = []
    #torchrun ile işlemleri başlat
    for idx in range(len(labaddrs) - 1, -1, -1):
    #for idx, labaddr in enumerate(labaddrs):
        labaddr = labaddrs[idx]
        command = torchruncommand.replace("<rank>", str(idx))
        print(f"{labaddr}")
        #print(f"{labaddr} {command}")
        thread = threading.Thread(target=consolerun, args=(labaddr, command,labdir))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

def startcustomdistributed (labaddrs:list[str] | None=None):
    labaddrs = getalives()
    labaddrs=labaddrs[:2]
    command = (f"eval \"$(~/anaconda3/bin/conda shell.bash hook)\" && "
                       f"conda activate base && "
                       f"python train.py > output.txt 2> error.txt")
    labdir = "balistika/Im2Match_distributed_custom"
    masteraddr = labaddrs[0]
    print(f"master machine is: {masteraddr.split('@')[0]}")
    masterconnect = getsshclientbyaddr(masteraddr)
    masterconnect.sudo("ps aux | grep 'python .*train.py' | grep -v grep | awk '{print $2}' | xargs kill -9", hide=True, warn=True, pty=True, password="HIDDEN")
    masterconnect.sudo("lsof -t -i :29400 | xargs sudo kill", hide=True, warn=True, pty=True, password="HIDDEN")
    with masterconnect.cd(labdir):
        masterconnect.run(f"chmod u+x ./train.py")
        masterconnect.run(command, hide=True)

def installrequirements(labaddrs: str | list[str]):
    """
    tüm yüklenecekleri commands listesi içine yükleme stringinin tamamı olarak yaz
    :param labaddrs:
    :return:
    """
    commands =[
        "pip3 install torch torchvision torchaudio",
        "conda install -c conda-forge gcc_linux-64 gxx_linux-64",
        "pip install opencv-python",
        "pip install netifaces",
        "pip install fabric"
    ]

    if type(labaddrs) != list: labaddrs=[labaddrs]

    def commander(command,labaddr):
        killallrunning([labaddr])
        labconnect = getsshclientbyaddr(labaddr)
        if command.startswith("sudo"):
            labconnect.sudo(f"{command} &", hide=True, warn=True, pty=True, password="HIDDEN")
        else:
            labconnect.run(f"eval \"$(~/anaconda3/bin/conda shell.bash hook)\" && conda activate base && {command} &")
        labconnect.close()

    for command in commands:

        threads = []

        for labaddr in labaddrs:

            thread = threading.Thread(target=commander, args=(command,labaddr))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        print(f"{command} -- done for all")

def removefolder(folderpath, labaddrs:list[str] | str):

    if type(labaddrs) != list: labaddrs=[labaddrs]

    def remover(folderpath, labaddr):
        killallrunning([labaddr])
        labconnect = getsshclientbyaddr(labaddr)
        labconnect.run(f"rm -rf {folderpath}", hide=True, warn=True)
        labconnect.close()
        print(f"{folderpath} removed at {labaddr}")

    threads = []

    for labaddr in labaddrs:

        thread = threading.Thread(target=remover, args=(folderpath,labaddr))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()





