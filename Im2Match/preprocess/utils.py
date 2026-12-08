import random
import pandas as pd
from PIL import Image, ImageOps
import numpy as np
from math import ceil, sqrt,floor
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
import os
from scipy.ndimage import rotate, zoom
from typing import Union, List
import cv2


def scaleimg(image:Image, scale_factor:float) -> Image.Image:
    # Orijinal boyutları al
    original_size = image.size

    # Görüntü modunu kontrol et (örneğin, "L", "LA", "RGB", "RGBA" olabilir)
    image_mode = image.mode

    # Yeni boyutları hesapla (scale factor ile)
    new_size = (int(original_size[0] * scale_factor), int(original_size[1] * scale_factor))

    # Görüntüyü yeniden boyutlandır
    scaled_image = image.resize(new_size, Image.Resampling.LANCZOS)

    # Eğer görüntü küçültülürse, boş alanları doldur (padding ekle)
    if scale_factor < 1.0:
        # Pad eklemek için ortalayarak pad
        delta_w = original_size[0] - new_size[0]
        delta_h = original_size[1] - new_size[1]
        padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))

        # 1 kanal (gri tonlama), 2 veya 4 kanal (alfa kanalı var), ya da RGB görüntüye göre padding uygula
        if image_mode in ["L", "LA"]:  # 1 veya 2 kanallı görüntü (gri tonlama)
            padded_image = ImageOps.expand(scaled_image, padding, fill=0)  # Gri tonlama için siyah dolgu
        elif image_mode in ["RGB", "RGBA"]:  # 3 veya 4 kanallı görüntü (renkli)
            padded_image = ImageOps.expand(scaled_image, padding, fill=(0, 0, 0))  # RGB için siyah dolgu
        return padded_image

    # Eğer görüntü genişletilmişse, kırp
    elif scale_factor > 1.0:
        # Orta bölümü orijinal boyuta göre kırp
        left = (new_size[0] - original_size[0]) // 2
        top = (new_size[1] - original_size[1]) // 2
        right = left + original_size[0]
        bottom = top + original_size[1]
        cropped_image = scaled_image.crop((left, top, right, bottom))
        return cropped_image

    # Eğer ölçek faktörü 1 ise, orijinal görüntüyü döndür
    else:
        return image

def multipimg(image:Image, scale_factor:float) -> Image.Image:
    # Görüntüyü numpy dizisine çevir
    img_array = np.array(image).astype(np.float32)

    # Tüm piksel değerlerini bu çarpanla çarp
    img_array *= scale_factor

    # Threshold ile maksimum değeri sınırla (örneğin 255)
    img_array = np.clip(img_array, 0, 255)

    # Değerleri tam sayıya çevir
    img_array = img_array.astype(np.uint8)

    # Numpy dizisini Pillow görüntüsüne geri çevir
    adjusted_image = Image.fromarray(img_array)

    return adjusted_image

def cropimg(image: Image.Image, crop_size: list[int, int]) -> Image.Image:
    h, w = crop_size
    image_width, image_height = image.size

    # Merkez noktayı bul
    center_y = image_height // 2
    center_x = image_width // 2

    # Başlangıç ve bitiş noktalarını hesapla
    start_y = max(0, center_y - h // 2)
    end_y = min(image_height, center_y + h // 2)
    start_x = max(0, center_x - w // 2)
    end_x = min(image_width, center_x + w // 2)

    # Kesit çıkar ve Image olarak döndür
    cropped_image = image.crop((start_x, start_y, end_x, end_y))
    return cropped_image

def displayimgs(listofimgs: list[Image], listofimgnames: list[str]=None):
    num_images = len(listofimgs)

    # Mümkün olan en kare yerleşimi bulmak için satır ve sütun sayısını hesapla
    cols = ceil(sqrt(num_images))  # Sütun sayısı karekökün tavanı
    rows = ceil(num_images / cols)  # Satır sayısı

    # Şekil boyutlarını ayarla (otomatik olarak sıkışık yerleştirme için)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    fig.tight_layout(pad=0)  # Tight fit, padding yok

    axs = axs.ravel()  # 2D aksları düzleştir (ravel), daha kolay indexleme için

    for i, img in enumerate(listofimgs):
        ax = axs[i]
        if listofimgnames is not None: ax.set_title(listofimgnames[i], fontsize=8)  # Başlık ekle

        # Görüntünün moduna göre gösterimi ayarla
        if img.mode == 'L':  # Gri tonlama
            ax.imshow(img, cmap='gray')
        elif img.mode == 'RGB':  # RGB görüntü
            ax.imshow(img)

        ax.axis('off')  # Boşlukları kaldır

    # Kullanılmayan subplotları kapat
    for j in range(i + 1, rows * cols):
        axs[j].axis('off')

    plt.show()

def getfirstfolder(path):
    # Verilen klasördeki ilk klasörü bul
    for entry in os.listdir(path):
        full_path = os.path.join(path, entry)
        if os.path.isdir(full_path):
            return entry
    return None

def getfirstfile (path,fileextension=None):
    # Verilen klasördeki ilk dosyayı bul
    for entry in os.listdir(path):
        full_path = os.path.join(path, entry)
        if os.path.isfile(full_path):
            if fileextension is not None and entry.endswith(fileextension):
                return full_path
    return None

def markparser(xml_string):
    """

    Args:
        xml_string: circles are in center, a point on circle order
                    all points in x,y in order

    Returns: all point are in x,y order

    """
    # XML'i çözümle
    root = ET.fromstring(xml_string)

    # Sonuçlar dict'ine her mark türü için merkez ve yarıçap ekle
    result = {}

    # Mark'ları dolaş
    for mark in root.findall('Mark'):
        mark_type = mark.get('Type')

        if not "EJECTOR" in mark_type:

            # Noktaları al
            points = mark.find('Shape').findall('Point')
            center = [float(coord) for coord in points[0].text.split(':')]
            on_circle = [float(coord) for coord in points[1].text.split(':')]

            # Merkezden çember üzerindeki noktaya olan mesafe: yarıçap
            radius = sqrt((on_circle[0] - center[0]) ** 2 + (on_circle[1] - center[1]) ** 2)

            # Sonuçları dict'e ekle
            result[mark_type.split("_")[0].lower()] = {
                'center': tuple(center),
                'radius': radius
            }

        else:
            points = [ [float(coord) for coord in x.text.split(':')] for x in mark.find('Shape').findall('Point')]
            # Sonuçları dict'e ekle
            result[mark_type.split("_")[0].lower()] = {
                'points': points
            }

    return result

def readrawimg(path):
    """direkt oku ve döndür height x width x channel x,y,z"""
    return np.array(Image.open(path))
def readimg(path):
    "input in x,y,z in height width channel from and return in z,y,x channel height width "
    img=readrawimg(path)
    return fixreadimnpdims(img)
def fixreadimnpdims(img:np.ndarray):
    """readim ile okunan numpy arrayinin channel first halede 3 boyutlu olmasını sağlıyor"""
    if img.ndim==2:
        return np.expand_dims(img, axis=0)
    elif img.ndim==3:
        return  np.transpose(img, (2, 0, 1))

def resizenp(im:np.ndarray,downsizeratio= None, outshape=None):
    """
    ya downsize ratio ya da outshape verilmeli outshape varsa onu baz alır
    yoksa outshape'i önce downsize ratio'ya göre hesaplar yine outshape'i baz alır
    Args:
        im: channelxheightxwidth
        downsizeratio: int
        outshape: [height,width]

    Returns:

    """
    if downsizeratio:
        outshape = im.shape
        outshape = [ outshape[0], outshape[1]//downsizeratio, outshape[2]//downsizeratio ]

    im= np.transpose(im, (1, 2, 0)) #okuyup height x width x channel'a çevir
    im= cv2.resize(im, outshape[1:],interpolation = cv2.INTER_NEAREST)
    if len(im.shape) == 2: return  np.expand_dims(im, axis=0)
    else: return np.array(im).transpose(2, 0, 1)

def readxml(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        xml_content = file.read()
    return xml_content

def makepath(path):
    if not os.path.exists(path):
        os.makedirs(path)
    return path

def rotatepoints(center, angle, points):
    #döndürme merkezi
    cx, cy = center

    # Rotasyon açısını radyan cinsine çevir
    angle_rad = np.deg2rad(angle)

    # Rotasyon matrisi
    rotation_matrix = np.array([
        [np.cos(angle_rad), -np.sin(angle_rad)],
        [np.sin(angle_rad), np.cos(angle_rad)]
    ])

    if type(points)==list:points=np.array(points)
    # Noktaları döndürme
    centered_points = points - np.array([cx, cy])  # Merkeze göre yerleştir
    rotated_points = np.dot(centered_points, rotation_matrix.T)  # Noktaları döndür
    rotated_points += np.array([cx, cy])  # Geri eski koordinat sistemine taşı
    return list(rotated_points)

def scalepoints(center,scalefactor,points):
    cx, cy = center
    centered_points = points - np.array([cx, cy])  # Merkeze göre noktaları yerleştir
    scaled_points = centered_points * scalefactor  # Noktaları ölçeklendir
    scaled_points += np.array([cx, cy])
    return list(scaled_points)

def rotatenpandpoints(image:np.array, angle, points=None):
    """
    Bir görüntüyü ve noktaları belirtilen derece kadar döndürür.

    Args:
    - image (numpy array): Channel, Y, X şeklinde numpy array (görüntü)
    - angle (float): Döndürme açısı, derece cinsinden, saat yönünde
    - points (numpy array): X, Y noktaları (N, 2) şeklinde numpy array array ya da list (x,y şeklinde)

    Returns:
    - rotated_image (numpy array): Döndürülmüş görüntü
    - rotated_points (numpy array): Döndürülmüş noktaların yeni X, Y koordinatları list (x,y) ikililerinden
    """

    # Görüntüyü döndürme
    rotated_image = rotate(image, -angle, axes=(1,2), reshape=False, mode='nearest')

    # Noktaları döndürme

    if points:
        h, w = image.shape[1], image.shape[2]  # Yükseklik ve genişlik
        cx, cy = w / 2, h / 2  # Görüntünün merkezi

        # Rotasyon açısını radyan cinsine çevir
        angle_rad = np.deg2rad(angle)

        # Rotasyon matrisi
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad), np.cos(angle_rad)]
        ])

        if type(points)==list:points=np.array(points)
        # Noktaları döndürme
        centered_points = points - np.array([cx, cy])  # Merkeze göre yerleştir
        rotated_points = np.dot(centered_points, rotation_matrix.T)  # Noktaları döndür
        rotated_points += np.array([cx, cy])  # Geri eski koordinat sistemine taşı

        return rotated_image, list(rotated_points)
    else:
        return rotated_image

def scalenpandpoints (image:np.array, scale_factor, points=None):
    """
    Bir görüntüyü belirtilen scale_factor kadar büyütür veya küçültür, ancak çıktı görüntü boyutu sabit kalır.
    Noktalar da buna göre yeniden ölçeklendirilir.

    Args:
    - image (numpy array): Channel, Y, X şeklinde numpy array (görüntü)
    - scale_factor (float): Görüntü büyütme/küçültme faktörü
    - points (numpy array): X, Y noktaları (N, 2) şeklinde numpy array

    Returns:
    - scaled_image (numpy array): Büyütülmüş/küçültülmüş görüntü, orijinal boyutunda
    - scaled_points (numpy array): Büyütülmüş/küçültülmüş noktaların yeni X, Y koordinatları
    """

    # Görüntüyü yeniden ölçekleme
    channels, orig_h, orig_w = image.shape
    scaled_image_full = zoom(image, (1, scale_factor, scale_factor), order=1)

    # Yeni ölçeklenmiş görüntünün boyutları
    scaled_h, scaled_w = scaled_image_full.shape[1], scaled_image_full.shape[2]

    # Orijinal boyutlara geri dönerken padding gerekebilir
    if scale_factor < 1:  # Küçültme işlemi, padding gerekli
        pad_y = (orig_h - scaled_h) // 2
        pad_x = (orig_w - scaled_w) // 2
        # Görüntüyü merkeze alıp etrafına padding ekle
        scaled_image = np.pad(scaled_image_full, ((0, 0), (pad_y, orig_h - scaled_h - pad_y), (pad_x, orig_w - scaled_w - pad_x)), mode='constant', constant_values=0)
    else:  # Büyütme işlemi, kırpma gerekli
        start_y = (scaled_h - orig_h) // 2
        start_x = (scaled_w - orig_w) // 2
        # Görüntüyü kırpma, orijinal boyuta döndür
        scaled_image = scaled_image_full[:, start_y:start_y + orig_h, start_x:start_x + orig_w]

    if points:
        if type(points)==list:points=np.array(points)
        # Noktaları ölçeklendirme
        cx, cy = orig_w / 2, orig_h / 2  # Orijinal görüntü merkezi
        centered_points = points - np.array([cx, cy])  # Merkeze göre noktaları yerleştir
        scaled_points = centered_points * scale_factor  # Noktaları ölçeklendir
        scaled_points += np.array([cx, cy])
        # # Eğer görüntü küçültüldüyse, padding'in etkisini dikkate al
        # if scale_factor < 1:
        #     scaled_points += np.array([pad_x, pad_y])
        # else:
        #     # Geri eski koordinat sistemine taşı
        #     scaled_points += np.array([cx, cy])

        return scaled_image, list(scaled_points)
    else:
        return scaled_image

def shiftnpandpoints (image:np.array,shift_x,shift_y,points:list=None):
    if points is not None:
        return shiftnp(image,shift_x, shift_y), [ [x[0]+shift_x,x[1]+shift_y] for x in points ]
    else:
        return shiftnp(image,shift_x,shift_y)

def shiftnp(image:np.array,shift_x,shift_y):

    if not shift_x and not shift_y: return image

    """image kare olmalı space 4 kenarındaki gidebileceği boşlukları gösteren flaot ya da int"""
    channels, height, width = image.shape

    # Yatay kaydırma
    if shift_x != 0:
        image = np.roll(image, shift_x, axis=2)  # En sağa-sola kaydırma
        if shift_x > 0:
            image[:, :, :shift_x] = 0  # Sol kenarı sıfırla doldur
        else:
            image[:, :, shift_x:] = 0  # Sağ kenarı sıfırla doldur

    # Dikey kaydırma
    if shift_y != 0:
        image = np.roll(image, shift_y, axis=1)  # Yukarı-aşağı kaydırma
        if shift_y > 0:
            image[:, :shift_y, :] = 0  # Üst kenarı sıfırla doldur
        else:
            image[:, shift_y:, :] = 0  # Alt kenarı sıfırla doldur

    return image


def multiplynp (image:np.array, multip):

    # Tüm piksel değerlerini bu çarpanla çarp
    image = image * multip

    # Threshold ile maksimum değeri sınırla (örneğin 255)
    image = np.clip(image, 0, 255)

    # Değerleri tam sayıya çevir
    image = image.astype(np.uint8)

    return image

def cropnparound(image:np.array,edgelen:Union[int, List[int]],point:list[int,int]=None):
    """
    point var ise pointi tam ortaya alacak şekilde dönüyor point yok ise görselin merkezini point olarak alıp
    edgelen
    Args:
        image: channel,y,x
        edgelen: int ya da [int,int]. int ise [int, int]'e çevirip kare şeklinde cropluyor
        point: x,y

    Returns:
        cropped inp around point
    """

    _,ylen,xlen = image.shape

    if type(edgelen)!=list: edgelen = [edgelen, edgelen]

    if point is None: point=[image.shape[1]/2,image.shape[2]/2]

    edgelen=[int(edgelen[0]),int(edgelen[1])]
    point = [int(point[0]),int(point[1])]

    paddingsizes=[[0,0],[0,0],[0,0]]

    l,r,t,b = point[0] - edgelen[0] // 2, point[0] + edgelen[0] // 2, point[1]-edgelen[1]//2, point[1]+edgelen[1]//2

    if l<0:
        paddingsizes[2][0] = -l
        l=0
    if t<0:
        paddingsizes[1][0] = -t
        t=0
    if r>xlen:
        paddingsizes[2][1] = r-xlen
        r=xlen
    if b>ylen:
        paddingsizes[1][1] = b-ylen
        b=ylen

    image = image[:, t:b, l:r]

    image = np.pad(image, paddingsizes, mode='constant', constant_values=0)

    return image

def displaynps(listofimgs: list[Image], listofimgnames: list[str] = None, saveto:str=None):
    """
    satır öncelikli basıyor verilen listenin sırasıyla önce ilk satırı dolsurup sonra ikinci satıra geçiyor
    np arrayler listofimgsteki channelxheightxwidth şeklinde channel =1 ise ya da channel yok ise heightxwidth ise grayscale basıyor
    Args:
        listofimgs:
        listofimgnames:
        saveto:

    Returns:

    """
    num_images = len(listofimgs)

    if num_images==1:
        img=listofimgs[0]
        if img.ndim == 2 :
            plt.imshow(img,cmap='gray')
        elif img.ndim == 3:
            if img.shape[0] == 1:
                plt.imshow(np.squeeze(img), cmap='gray')
            elif img.shape[0] == 2:
                img_rgb = np.pad(img, ((0, 1), (0, 0), (0, 0)), mode='constant', constant_values=0)
                plt.imshow(np.transpose(img_rgb, (1, 2, 0)))
            elif img.shape[0] == 3:
                plt.imshow(np.transpose(img, (1, 2, 0)))
        if listofimgnames: plt.title(listofimgnames[0])
        plt.xticks([])
        plt.yticks([])
    else:

        # Mümkün olan en kare yerleşimi bulmak için satır ve sütun sayısını hesapla
        cols = ceil(sqrt(num_images))  # Sütun sayısı karekökün tavanı
        rows = ceil(num_images / cols)  # Satır sayısı

        # Şekil boyutlarını ayarla (otomatik olarak sıkışık yerleştirme için)
        fig, axs = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        fig.tight_layout(pad=2)  # Tight fit, padding yok

        axs = axs.ravel()  # 2D aksları düzleştir (ravel), daha kolay indexleme için

        for i, img in enumerate(listofimgs):
            ax = axs[i]

            if listofimgnames is not None:
                title = listofimgnames[i]
                if len(title) > 30: title = title[:30] + '\n' + title[30:]
                ax.set_title(title, fontsize=8)  # Başlık ekle

            # Görüntü kanalsızsa grayscale olarak göster
            if img.ndim == 2:
                ax.imshow(img, cmap='gray')
            elif img.ndim == 3 :
                # Görüntü 1 kanallıysa grayscale olarak göster
                if img.shape[0] == 1:
                    ax.imshow(np.squeeze(img), cmap='gray')
                #2 kanallıysa dummy 3. kanal ekle 0 olarak rgb olarak bas
                elif img.shape[0] == 2:
                    img_rgb = np.pad(img, ((0, 1), (0, 0), (0, 0)), mode='constant', constant_values=0)
                    ax.imshow(np.transpose(img_rgb, (1, 2, 0)))
                # Görüntü 3 kanallıysa RGB olarak göster
                elif  img.shape[0] == 3:
                    ax.imshow(np.transpose(img, (1, 2, 0)))

            ax.axis('off')  # Boşlukları kaldır

        # Kullanılmayan subplotları kapat
        for j in range(i + 1, rows * cols):
            axs[j].axis('off')

    if saveto is not None:
        plt.savefig(saveto)
    else:
        plt.show()

    plt.cla()
    plt.clf()
    plt.close(fig)

def xmlpath2dict(xml_file,
                 keys=["id", "date", "caliber", "ejectorAngle",
                       "maxDepthInMicrons", # "mindepthinmicrons" hep 0 onu alma
                       "widthInMicrons" # , "heightInMicrons" ile "widthInMicrons" aynı değer hep onadan bunlardan birini al
                       ] ) :
    tree = ET.parse(xml_file)
    root = tree.getroot()

    # Gerekli alanları kök etiketlerinden alıyoruz
    header = root.find('header')

    # id, caliber, date gibi bilgileri alıyoruz
    data = { k:header.attrib.get(k) for k in keys }

    #mindepthin

    return data


def maskpolygon(image, points):
    """
    Verilen görseldeki poligon dışındaki pikselleri sıfırlayan fonksiyon.

    image: channel x height x width boyutunda numpy dizisi
    points: (x, y) noktalarından oluşan kapalı poligonun noktaları (liste veya numpy dizisi)
    """

    height, width = image.shape[1], image.shape[2]

    # Boş bir maske oluştur (aynı boyutta, 1 kanal)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Poligonun içine gelen yerlere 1 koy
    if type(points) == list: points = np.array(points)
    points = np.array(points, dtype=np.int32)  # (x, y) noktalarını numpy array olarak al
    cv2.fillPoly(mask, [points], 1)  # Poligonu doldur

    # Kanal boyutunu ekle (aynı boyuta getirmek için)
    mask = mask[np.newaxis, :, :]  # (1, height, width) olacak şekilde

    # Maskeyi uygula: poligon dışındaki pikseller sıfırlanacak
    masked_image = image * mask

    return masked_image


def maskcircle(image, center, radius):
    """
    Verilen görselde çemberin dışındaki pikselleri sıfırlayan fonksiyon.

    image: channel x height x width boyutunda numpy dizisi
    center: (x, y) formatında çemberin merkezi
    radius: çemberin yarıçapı
    """
    center = [int(x) for x in center]
    radius = int(radius)

    # Görselin yüksekliği ve genişliğini al
    height, width = image.shape[1], image.shape[2]

    # Boş bir maske oluştur (aynı boyutta, 1 kanal)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Çemberi maskeye çiz (merkez ve yarıçap kullanarak)
    cv2.circle(mask, center, radius, 1, thickness=-1)  # Çemberi doldur (thickness=-1 ile)

    # Kanal boyutunu ekle (aynı boyuta getirmek için)
    mask = mask[np.newaxis, :, :]  # (1, height, width) olacak şekilde

    # Maskeyi uygula: çember dışındaki pikseller sıfırlanacak
    masked_image = image * mask

    return masked_image


def dict2str(x,numoftabs=0):
    #dict içi dict olabilecek configler için bu normalizer conf txt dosyası için kullanılıyor
    returnstr=""
    if type(x)==dict:
        for key, val in x.items():
            returnstr += "\n"+"".join(["\t" for _ in range(numoftabs)]) +str(key)+ ": " + dict2str(val,numoftabs+1)
    elif isinstance(x,pd.DataFrame):
        # DataFrame to string and add tabs for each line
        df_str = x.to_string()
        df_str_lines = df_str.split("\n")
        tabs="".join(["\t" for _ in range(numoftabs)])
        tabbed_df_str = "\n".join([tabs+line for line in df_str_lines])
        returnstr += "\n"+tabbed_df_str
    else:
        returnstr += str(x)
    return returnstr

def sortdf(df:pd.DataFrame) ->pd.DataFrame:
    """
    colnamelerin önemli olmadığı datalarda sort bu sister1 sister2 ya da 0 1 2 gibi olanlarda
    verilen df de önce her satırı kendi içinde sort ediyor sonra ilk sütuna göre df'yi sort ediyor
    özellikle distributed yapılanlarda tüm makinalarda aynı df olduğuna emin olmak için öenmli bu
    genelde sisterlar için flan kullanılıyor buna metayı flan verme metayı direkt caseid'ye göre sırala geç
    çok sütunlu her sütununda caseid olan dataframeler için

    Args:
        df:

    Returns:

    """

    # 1. Satır bazında sıralama
    def sort_row(row):
        non_nulls = sorted([x for x in row if pd.notnull(x)])  # None olmayanları sırala
        nulls = [np.nan] * (len(row) - len(non_nulls))  # Kalan kısmı NaN ile doldur
        return non_nulls + nulls

    colnames = df.columns

    # Satır bazında sıralama yap
    df = df.apply(sort_row, axis=1, result_type='expand')

    # 2. İlk sütuna göre tüm DataFrame'i sıralama
    df = df.sort_values(by=0, ignore_index=True)

    df.columns = colnames

    return df

def minenclosingcircle(points:list):
    """y,x şeklinde liste içinde gelicek noktalar [(y,x),(y,x)]
    bunları içine alan en küçük çemberin merkezi ve yarı çapını dönüyor merkez yine y,x şeklinde"""
    pts = np.asarray(points, dtype=np.float32)
    # cv2.minEnclosingCircle -> (x, y), radius
    center_xy, radius = cv2.minEnclosingCircle(pts)
    # cv2 çıktısını y,x olarak çevir
    center_yx = (center_xy[1], center_xy[0])
    return center_yx, radius
