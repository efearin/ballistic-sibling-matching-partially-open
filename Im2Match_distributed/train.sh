#!/bin/bash
####
# Denenmesi denendiyse bile çok eskiden denendi güncellenmesi lazım güvenme çalıştırma
####

# bu kodu lab ana makina çalıştıracak sırasıyla farklı conf'larda torchrun başlatacak makinalarda
# ana makinada "chmod +x train.sh" ile bu koda çalıştırma izni ver
# "./distributed_train.sh" ile de çalıştır

CONFS=("--trainid=40" "--trainid=41")

MACHINES=("HIDDEN@HIDDEN" "HIDDEN@HIDDEN")

for CONF in "${CONFS[@]}"
do

    for MACHINE in "${MACHINES[@]}"
    do
        echo "Connecting to $MACHINE_USER and starting torchrun..."

        # SSH ile bağlanıp torchrun çalıştırıyoruz
        ssh "$MACHINE" "
            cd balistika/Im2Match_distributed &&
            eval \"$(~/anaconda3/bin/conda shell.bash hook)\" &&
            conda activate base &&
            torchrun --rdzv-id=456 --rdzv-backend=c10d --rdav-endpoint=HIDDEN:29400 train.py $CONF > output.txt 2> error.txt"

        echo "torchrun started on $MACHINE_USER"
    done

    # Son olarak kendi makinenizde torchrun başlatın
    echo "Starting torchrun on local machine..."

    eval \"$(~/anaconda3/bin/conda shell.bash hook)\" &&
    conda activate base &&
    torchrun --rdzv-id=456 --rdzv-backend=c10d --rdav-endpoint=localhost:29400 train.py "$CONF" > output.txt 2> error.txt

    echo "All machines are running torchrun!"

done