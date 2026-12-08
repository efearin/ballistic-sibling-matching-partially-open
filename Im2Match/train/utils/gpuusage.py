import torch

def gpuusages():
    if torch.cuda.is_available():

        total_gpus = torch.cuda.device_count()
        print(f"Toplam GPU Sayısı: {total_gpus}\n")

        gpustates={}

        for gpu_index in range(total_gpus):

            device_name = torch.cuda.get_device_name(gpu_index)
            device_id = torch.cuda.device(torch.cuda.device(gpu_index))
            #device_serial_number = torch.cuda.get_device_properties(gpu_index).uuid #desteklenmiyor yeni sürümde

            total_mem = torch.cuda.get_device_properties(gpu_index).total_memory / (1024 ** 3)  # GB cinsinden
            reserved_mem = torch.cuda.memory_reserved(gpu_index) / (1024 ** 3)  # GB cinsinden
            allocated_mem = torch.cuda.memory_allocated(gpu_index) / (1024 ** 3)  # GB cinsinden

            print(f"GPU {gpu_index}:")
            print(f"  Device name: {device_name}")
            print(f"  Device id: {device_id}")
            #print(f"  Device serial number: {device_serial_number}")
            print(f"  Total memory: {total_mem:.2f} GB")
            print(f"  Reserved memory: {reserved_mem:.2f} GB")
            print(f"  Memory in use: {allocated_mem:.2f} GB\n")

            gpustates[gpu_index]={"total":total_mem,"reserved":reserved_mem,"allocated":allocated_mem}
    else:

        print("GPU bağlı değil ya da kullanılamıyor.")
        gpustates=None

    return gpustates




