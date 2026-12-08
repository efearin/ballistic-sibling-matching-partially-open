def mergeslicelist(slice_list):
    if not slice_list:
        return []

    # 1. Adım: Listeyi başlangıç (start) değerine göre sırala.
    # Bu, karışık sıradaki slice'ların (örn: önce 3:5, sonra 0:3 gelmesi) düzgün birleşmesini sağlar.
    sorted_slices = sorted(slice_list, key=lambda s: s.start if s.start is not None else 0)

    merged = []
    # İlk elemanı 'üzerinde çalışılan' (current) olarak al
    current = sorted_slices[0]

    for next_slice in sorted_slices[1:]:
        # 2. Adım: Bitişiklik ve Step kontrolü
        # 'current'ın sonu, 'next'in başına eşit mi? Ve adımları (step) aynı mı?
        if current.stop == next_slice.start and current.step == next_slice.step:
            # Eşleşme var: Yeni bir slice oluştur (başlangıç aynı kalır, bitiş uzar)
            current = slice(current.start, next_slice.stop, current.step)
        else:
            # Eşleşme bozuldu: Şu anki 'current'ı listeye ekle ve yeniye geç
            merged.append(current)
            current = next_slice

    # 3. Adım: Döngü bittiğinde elde kalan son parçayı ekle
    merged.append(current)

    return merged