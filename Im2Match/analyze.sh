#!/bin/bash

#SBATCH --account=HIDDEN
#SBATCH --time=02:00:00
#SBATCH --job-name=Im2Match_analyze

#SBATCH --partition=akya-cuda #debug #akya-cuda #akya-cuda #akya-cuda #barbunsa 20 ve katları akya ise 10 ve katları cpu alman lazım gpu başına

## Debug kuyruğunu kullanacaksan ve GPU lazımsa Eğer debug içinde hem barbun hem akya varsa mimariyi sabitlemek için alt satırı açabilirsiniz:
##SBATCH --constraint=akya-cuda

#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1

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

# 4. HATA AYIKLAMA (Bunu logda görmek içimizi rahatlatır)
echo "------------------------------------------------"
echo "Calistirilan Node: $HOSTNAME"
echo "Hangi Python?: $(which python)"
echo "We have the modules: $(module list 2>&1)"
nvidia-smi
python -c "import torch; print(f'TORCH GPU ERISIMI: {torch.cuda.is_available()}')"
echo "------------------------------------------------"

# 5. CPU LOGLAMA (Arka Planda) ---
# Her 1 saniyede bir tüm çekirdeklerin kullanımını kaydeder -> cpu_usage.log
# Not: mpstat TRUBA'da genellikle 'sysstat' paketiyle gelir.
echo "CPU Loglama baslatiliyor. Loglar cpu_usage csv dosyasında"
if command -v mpstat &> /dev/null
then
    # Tüm çekirdekleri (-P ALL) 1 saniye aralıklarla izle
    mpstat -P ALL 1 > cpu_usage_${SLURM_JOB_ID}.csv &
    CPU_LOG_PID=$!
else
    echo "UYARI: mpstat komutu bulunamadi, CPU detayli loglanamayacak."
    # Alternatif basit CPU loglama (top komutu ile)
    top -b -d 1 -n 3600 | grep "Cpu(s)" > cpu_usage_simple_${SLURM_JOB_ID}.csv &
    CPU_LOG_PID=$!
fi

# 6. GPU LOGLAMA (Arka Planda) ---
# Her 1 saniyede bir: Tarih, GPU Kullanımı(%), Bellek Kullanımı(%) -> gpu_usage.csv
echo "GPU Loglama baslatiliyor. Loglar gpu_usage csv dosyasında"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory --format=csv -l 1 > gpu_usage_${SLURM_JOB_ID}.csv &
GPU_LOG_PID=$!


#which python > python_path_from_job.txt
#python --version >> python_path_from_job.txt
#python -m pip list > pip_list_from_job.txt

# 7 kodu başlat
python analyze.py > ${SLURM_JOB_NAME}_output.log 2> ${SLURM_JOB_NAME}_error.log

# 8 TEMİZLİK (İş bitince loglamayı durdur) ---
echo "Analyze bitti. Loglayicilar kapatiliyor..."
kill $GPU_LOG_PID
kill $CPU_LOG_PID

# 9 dosyalar nerde bas ekrana
echo "Analiz Dosyalari Hazir:"
echo "1. GPU Verisi: gpu_usage_${SLURM_JOB_ID}.csv"
echo "2. CPU Verisi: cpu_usage_${SLURM_JOB_ID}.csv"