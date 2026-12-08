#!/bin/bash

#SBATCH --account=HIDDEN
#SBATCH --time=00:30:00 #debugta 30 çekirdek 35 dakika sürdü 1000 ve 116 set birlikte
#SBATCH --job-name=Im2Match_preprocess

#SBATCH --partition=debug #barbun
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:0

source /etc/profile #module komutunu tanımıyor yoksa bunun olması lazım önce modül yükleyebilmek için

module purge # tüm modülleri kaldır önce
module load apps/truba-ai/gpu-2024.0 #modülü yükle
#module load /arf/sw/apps/truba-ai/gpu/miniforge3-2024/envs/gpu-2024.0/bin/python # bunu kullanma tam yolda yükleyemiyor

echo "We have the modules: $(module list 2>&1)" > ${SLURM_JOB_ID}.info

#which python > python_path_from_job.txt
#python --version >> python_path_from_job.txt
#python -m pip list > pip_list_from_job.txt

### jobs
python preprocess.py > ${SLURM_JOB_NAME}output.log 2> ${SLURM_JOB_NAME}error.log

echo "Preprocess bitti."