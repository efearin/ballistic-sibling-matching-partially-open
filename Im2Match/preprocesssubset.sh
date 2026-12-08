#!/bin/bash

#SBATCH --account=HIDDEN
#SBATCH --time=00:02:00
#SBATCH --job-name=Im2Match_preprocesssubset

#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:0

# BU SATIR ÇOK KRİTİK: Login node'daki kirliliği (conda, path vb.) getirme!
#SBATCH --export=NONE

# 1. Ortam Hazırlığı (Environment Setup)
# Slurm environment değişkenlerini geri yükle (export=NONE yaptığımız için gerekli)
unset SLURM_EXPORT_ENV

# Profil dosyasını kaynak al (Modül komutlarının çalışması için şart)
source /etc/profile

# 2. Tam Temizlik
module purge
unset PYTHONPATH
unset LD_LIBRARY_PATH

# 3. Modülü Yükle (İnteraktifte çalışan modül)
module load apps/truba-ai/gpu-2024.0

#which python > python_path_from_job.txt
#python --version >> python_path_from_job.txt
#python -m pip list > pip_list_from_job.txt

# 7 kodu başlat
python preprocesssubset.py > ${SLURM_JOB_NAME}_output.log 2> ${SLURM_JOB_NAME}_error.log

echo "Preprocesscubset bitti."