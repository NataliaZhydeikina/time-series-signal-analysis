# --------------------------- Homework_1  ------------------------------------

'''
Виконав: Жидейкіна Наталія
Homework_1, варіант 11, ІІ рівень складності:
Закони зміни похибки – нормальний, рівномірний;
Закони зміни досліджуваного процесу – кубічний, лінійний.
Реальні дані – 3 показники (Купівля, Продаж, КурсНбу).
'''

import os
import numpy as np
import pandas as pd
import math as mt
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup as bs


# ------------------------ ФУНКЦІЯ парсингу реальних даних --------------------------

def file_parsing(URL, File_name, Data_name):
    if not os.path.exists(File_name):
        raise FileNotFoundError(f"Файл '{File_name}' не знайдено. Покладіть файл у папку зі скриптом.")
    d = pd.read_excel(File_name)
    for name, values in d[[Data_name]].items():
        pass  # просто зчитуємо дані стовпця
    S_real = np.zeros((len(values)))
    for i in range(len(values)):
        S_real[i] = values[i]
    print('Джерело даних: ', URL)
    return S_real


# ---------------------- ФУНКЦІЇ тестової аддитивної моделі -------------------------

# ----------- Рівномірний закон розподілу номерів аномальних вимірів (АВ) ------------
def randomAM(n):
    SAV = np.zeros((nAV))
    S = np.zeros((n))
    for i in range(n):
        S[i] = np.random.randint(0, iter)  
    mS = np.median(S)
    dS = np.var(S)
    scvS = mt.sqrt(dS)
    
    for i in range(nAV):
        SAV[i] = mt.ceil(np.random.randint(1, iter))  
    return SAV


# ------------------------- Нормальний закон розподілу похибки -----------------------
def randoNORM(dm, dsig, iter):
    S = np.random.normal(dm, dsig, iter)  
    mS = np.median(S)
    dS = np.var(S)
    scvS = mt.sqrt(dS)
    print('------- статистичні характеристики НОРМАЛЬНОЇ похибки вимірів -----')
    print('математичне сподівання ВВ =', mS)
    print('дисперсія ВВ =', dS)
    print('СКВ ВВ =', scvS)
    print('------------------------------------------------------------------')
    
    plt.hist(S, bins=20, facecolor="blue", alpha=0.5)
    plt.title("Гістограма: Нормальний розподіл похибки")
    plt.show()
    return S


# ---- ДОДАНО ДЛЯ II РІВНЯ: Рівномірний закон розподілу похибки (шуму) -------------
def randoUNIFORM(low_bound, high_bound, iter):
    S = np.random.uniform(low_bound, high_bound, iter)
    mS = np.median(S)
    dS = np.var(S)
    scvS = mt.sqrt(dS)
    print('------- статистичні характеристики РІВНОМІРНОЇ похибки вимірів ----')
    print('математичне сподівання ВВ =', mS)
    print('дисперсія ВВ =', dS)
    print('СКВ ВВ =', scvS)
    print('------------------------------------------------------------------')
    
    plt.hist(S, bins=20, facecolor="green", alpha=0.5)
    plt.title("Гістограма: Рівномірний розподіл похибки")
    plt.show()
    return S


# ------------------- Модель ідеального тренду 1: Кубічний закон ----------------------
def Model_Cubic(n):
    S0 = np.zeros((n))
    for i in range(n):
        S0[i] = (0.0000000005 * i * i * i)    
    return S0


# ------------------- ДОДАНО ДЛЯ II РІВНЯ: Модель ідеального тренду 2: Лінійний закон -
def Model_Linear(n):
    S0 = np.zeros((n))
    for i in range(n):
        S0[i] = (0.005 * i)  # Лінійна залежність
    return S0


# ------------------------------ Адитивна модель виміру ------------------------------
def Model_Additive(SN, S0N, n):
    SV = np.zeros((n))
    for i in range(n):
        SV[i] = S0N[i] + SN[i]
    return SV


# ------------------- Модель виміру з урахуванням аномальних вимірів (АВ) -------------
def Model_With_AV(S0, SV, nAV, Q_AV, dsig):
    SV_AV = SV.copy()  
    SSAV = np.random.normal(0, (Q_AV * dsig), nAV)  
    for i in range(nAV):
        k = int(SAV[i])
        if k < len(SV_AV):
            SV_AV[k] = S0[k] + SSAV[i]        
    return SV_AV


# ----------------------- Обчислення статистичних характеристик -----------------------
def Stat_characteristics(SL, trend_type, Text):
    
    def Trend_MLS(SL, trend_type):
        iter = len(SL)
        Yout = MNK_Stat_characteristics(SL, trend_type)  
        SL0 = np.zeros((iter))
        for i in range(iter):
            SL0[i] = SL[i] - Yout[i, 0]
        return SL0

    SL0 = Trend_MLS(SL, trend_type)        

    mS = np.mean(SL0)
    dS = np.var(SL0)
    scvS = mt.sqrt(dS)
    print('------------', Text, '-------------')
    print('математичне очікування ВВ =', mS)
    print('дисперсія ВВ =', dS)
    print('СКВ ВВ =', scvS)
    print('-----------------------------------------------------')
    return


# ------- АДАПТОВАНО ДЛЯ II РІВНЯ: Універсальний МНК для різних типів тренду ---------
def MNK_Stat_characteristics(S0, trend_type):
    iter = len(S0)
    Yin = np.zeros((iter, 1))
    
    for i in range(iter):  
        Yin[i, 0] = float(S0[i])
        
    if trend_type == 'cubic':
        # 4 стовпці: 1, i, i^2, i^3
        F = np.ones((iter, 4))
        for i in range(iter):
            F[i, 1] = float(i)
            F[i, 2] = float(i * i)
            F[i, 3] = float(i * i * i)
    elif trend_type == 'linear':
        # 2 стовпці: 1, i
        F = np.ones((iter, 2))
        for i in range(iter):
            F[i, 1] = float(i)
            
    FT = F.T
    FFT = FT.dot(F)
    FFTI = np.linalg.inv(FFT)
    FFTIFT = FFTI.dot(FT)
    C = FFTIFT.dot(Yin)
    Yout = F.dot(C)
    return Yout


# ----------------------------------- Візуалізація -----------------------------------
def Plot_AV(S0_L, SV_L, Text):
    plt.clf()
    plt.plot(SV_L, label='Виміри з шумом/Реальні дані')
    if S0_L is not None:
        plt.plot(S0_L, label='Ідеальний тренд', linewidth=2)
    plt.ylabel(Text)
    plt.legend()
    plt.show()
    return


# -------------------------------- БЛОК ГОЛОВНИХ ВИКЛИКІВ ----------------------------------

if __name__ == '__main__':

    # Сегмент глобальних констант
    n = 10000                       
    iter = int(n)
    Q_AV = 3                        
    nAVv = 10
    nAV = int((iter * nAVv) / 100)  
    
    # Параметри нормального шуму
    dm = 0
    dsig = 5                        
    
    # Параметри рівномірного шуму (межі від -8 до 8, щоб дисперсія була схожою)
    low_bound = -8
    high_bound = 8

    # Базова генерація номерів аномальних вимірів
    SAV = randomAM(n)                  

    print("\n================== КОМБІНАЦІЯ 1: КУБІЧНИЙ ТРЕНД + НОРМАЛЬНИЙ ШУМ ==================")
    S0_cubic = Model_Cubic(n)
    S_norm = randoNORM(dm, dsig, iter)
    
    SV_c_n = Model_Additive(S_norm, S0_cubic, n)
    Plot_AV(S0_cubic, SV_c_n, 'Кубічний тренд + Норм. шум')
    plt.hist(SV_c_n, bins=20, facecolor="blue", alpha=0.5)
    plt.title("Гістограма: Адитивна модель (Кубічний тренд + Норм. шум)")
    plt.show()
    Stat_characteristics(SV_c_n, 'cubic', 'Вибірка: Кубічний тренд + Норм. шум')

    SV_c_n_AV = Model_With_AV(S0_cubic, SV_c_n, nAV, Q_AV, dsig)
    Plot_AV(S0_cubic, SV_c_n_AV, 'Кубічний тренд + Норм. шум + АВ')
    plt.hist(SV_c_n_AV, bins=20, facecolor="blue", alpha=0.5)
    plt.title("Гістограма: Адитивна модель з АВ (Кубічний + Норм.)")
    plt.show()
    Stat_characteristics(SV_c_n_AV, 'cubic', 'Вибірка: Кубічний тренд + Норм. шум + АВ')


    print("\n================== КОМБІНАЦІЯ 2: ЛІНІЙНИЙ ТРЕНД + РІВНОМІРНИЙ ШУМ =================")
    S0_linear = Model_Linear(n)
    S_unif = randoUNIFORM(low_bound, high_bound, iter)

    SV_l_u = Model_Additive(S_unif, S0_linear, n)
    Plot_AV(S0_linear, SV_l_u, 'Лінійний тренд + Рівном. шум')
    plt.hist(SV_l_u, bins=20, facecolor="green", alpha=0.5)
    plt.title("Гістограма: Адитивна модель (Лінійний тренд + Рівном. шум)")
    plt.show()
    Stat_characteristics(SV_l_u, 'linear', 'Вибірка: Лінійний тренд + Рівном. шум')

    SV_l_u_AV = Model_With_AV(S0_linear, SV_l_u, nAV, Q_AV, (high_bound - low_bound) / (2 * mt.sqrt(3)))
    Plot_AV(S0_linear, SV_l_u_AV, 'Лінійний тренд + Рівном. шум + АВ')
    plt.hist(SV_l_u_AV, bins=20, facecolor="green", alpha=0.5)
    plt.title("Гістограма: Адитивна модель з АВ (Лінійний + Рівном.)")
    plt.show()
    Stat_characteristics(SV_l_u_AV, 'linear', 'Вибірка: Лінійний тренд + Рівном. шум + АВ')


    print("\n================== АНАЛІЗ РЕАЛЬНИХ ДАНИХ (3 ПОКАЗНИКИ) ==================")
    # Файл 'Oschadbank (USD).xls' має бути в папці зі скриптом
    indicators = ['Купівля', 'Продаж', 'КурсНбу']
    
    for ind in indicators:
        try:
            print(f"\n--- Обробка показника: {ind} ---")
            SV_Real = file_parsing('https://www.oschadbank.ua/rates-archive', 'Oschadbank (USD).xls', ind)
            
            # Оскільки реальний тренд курсу валют зазвичай ближчий до лінійного/поліноміального,
            # оцінимо його за допомогою лінійної моделі МНК, як це дозволено комбінаторикою.
            Plot_AV(None, SV_Real, f'Курс USD ({ind}) в 2022/23 році')
            Stat_characteristics(SV_Real, 'linear', f'Реальні дані ({ind}) за Ощадбанком')
        except Exception as e:
            print(f"[ПОМИЛКА] Не вдалося обробити показник '{ind}': {e}")


# ======================== ДОДАТКОВЕ ЗАВДАННЯ  ============================
# Парсинг сайту: https://stat.gov.ua/uk/datasets
# Мета: отримати список наборів відкритих даних Держстату України
# =================================================================================

def parse_stat_gov_datasets(url='https://stat.gov.ua/uk/datasets'):
# Парсинг сторінки відкритих наборів даних Державної служби статистики України.
# Витягує: назву датасету, тип, опис (частота), теми, посилання.
# Зберігає результат у CSV та Excel.
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                      'AppleWebKit/537.36 (KHTML, like Gecko) '
                      'Chrome/120.0.0.0 Safari/537.36'
    }

    print(f"\n{'='*60}")
    print("ПАРСИНГ: https://stat.gov.ua/uk/datasets")
    print('='*60)

    try:
        response = requests.get(url, headers=headers, timeout=15)
        print(f"HTTP статус: {response.status_code}")
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[ПОМИЛКА] Не вдалося підключитися до сайту: {e}")
        return None

    soup = bs(response.text, 'html.parser')

    # Кожен датасет — article.node--type-dataset всередині div.views-row
    articles = soup.find_all('article', class_='node--type-dataset')
    print(f"Знайдено датасетів: {len(articles)}")

    result_list = []
    for article in articles:
        # Тип датасету (Опис показників / Набір даних)
        indicator_tag = article.find('span', class_='indicator')
        dataset_type = indicator_tag.get_text(strip=True) if indicator_tag else ''

        # Назва та посилання
        title_link = article.find('h2').find('a') if article.find('h2') else None
        title = title_link.get_text(strip=True) if title_link else ''
        href = title_link['href'] if title_link else ''
        if href.startswith('/'):
            href = 'https://stat.gov.ua' + href

        # Опис / частота оновлення (перший <p> в node__content)
        desc_tag = article.find('div', class_='field--name-body')
        description = desc_tag.get_text(strip=True) if desc_tag else ''

        # Теми (taxonomy-term)
        topics_div = article.find('div', class_='field--name-field-topics')
        topics = []
        if topics_div:
            for term in topics_div.find_all('div', class_='field__item'):
                topics.append(term.get_text(strip=True))
        topics_str = '; '.join(dict.fromkeys(topics))  # унікальні теми, зберігаємо порядок

        if title:
            result_list.append({
                'Назва датасету': title,
                'Тип': dataset_type,
                'Частота / Опис': description,
                'Теми': topics_str,
                'Посилання': href,
            })

    if not result_list:
        print("[УВАГА] Не знайдено датасетів. Зберігаємо HTML → stat_gov_raw.html")
        with open('stat_gov_raw.html', 'w', encoding='utf-8') as f:
            f.write(response.text)
        return None

    df = pd.DataFrame(result_list)
    print(f"\nПерші 10 датасетів:")
    print(df.head(10).to_string(index=False))

    df.to_csv('stat_gov_datasets.csv', index=False, encoding='utf-8-sig')
    df.to_excel('stat_gov_datasets.xlsx', index=False)
    print(f"\nВсього зібрано: {len(df)} датасетів")
    print("Збережено: stat_gov_datasets.csv  та  stat_gov_datasets.xlsx")
    return df


if __name__ == '__main__':
    parse_stat_gov_datasets()