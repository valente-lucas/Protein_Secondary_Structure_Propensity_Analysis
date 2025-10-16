import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import statsmodels.api as sm 
import pylab as py 
from scipy.stats import norm
from scipy.stats import truncnorm
from scipy.optimize import minimize
from collections import OrderedDict
from Bio import SeqIO
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical 

#from Bio import PDB
arquivo_fasta = "C:/Users/lucas/Documents/Trabalhos/Data_Science/Portfolio/Propensity_secondary_structure/cullpdb_pc20.0_res0.0-3.5_noBrks_noDsdr_len40-1000_R0.25_Xray_d2024_06_03_chains3190.fasta"

data=[]
for sequence in SeqIO.parse(arquivo_fasta,"fasta"):
    data.append({'ID':sequence.id[:4],'ID_chain':sequence.id[4:],'seq_carac':str(sequence.seq), 'seq_bin':[0,0,0,0,0]*len(sequence.seq),'length_seq':len(sequence.seq), 'SS3_seq_carac':'C'*len(sequence.seq), 'SS3_seq_bin':[0,0,0,0,0]*len(sequence.seq), 'SS8_seq_carac':'L'*len(sequence.seq), 'SS8_seq_bin':[0,0,0,0,0]*len(sequence.seq)})

df = pd.DataFrame(data)
lista_seq_helix_global = []
lista_seq_sheet_global = []
lista_seq_sheet_group_global=[]

def codigo_cif(filepath, ID_CHAIN, SS3, SS8, SS_CARAC):
    lista_seq_helix = []
    lista_seq_sheet = []
    lista_seq_sheet_group=[]
    lista_SS3 = list(SS3)
    lista_SS8 = list(SS8)
    lista_SS = list(SS_CARAC)
    
    mmcif_dict = MMCIF2Dict(filepath)
    Id_chain = mmcif_dict.get('_struct_conf.beg_auth_asym_id', [])
    inicial_helix_residues = mmcif_dict.get('_struct_conf.beg_label_seq_id', []) 
    final_helix_residues = mmcif_dict.get('_struct_conf.end_label_seq_id', [])
    helix_types = mmcif_dict.get('_struct_conf.pdbx_PDB_helix_class', [])
   
    for i in range(len(inicial_helix_residues)):
        if Id_chain[i] == ID_CHAIN:
            start = int(inicial_helix_residues[i]) - 1
            end = int(final_helix_residues[i])
            lista_SS3[start:end] = ['H'] * (end - start)
            helix_seq_cut = lista_SS[start:end]
            lista_seq_helix.append(helix_seq_cut)
            helix_type = int(helix_types[i])
            helix_symbol = 'H' if helix_type in [1, 2, 4, 6, 7, 8] else 'I' if helix_type == 3 else 'G'
            lista_SS8[start:end] = [helix_symbol] * (end - start)
    
    inicial_sheet_residues = mmcif_dict.get('_struct_sheet_range.beg_label_seq_id', [])
    final_sheet_residues = mmcif_dict.get('_struct_sheet_range.end_label_seq_id', [])
    Id_chain_sheet = mmcif_dict.get('_struct_sheet_range.end_auth_asym_id', [])
    sheet_id_set= mmcif_dict.get('_struct_sheet_range.sheet_id')
    #sheet_id_set= set(sheet_id)

    processed_sheets = []
    
    for i in range(len(inicial_sheet_residues)):
        if Id_chain_sheet[i] == ID_CHAIN:
            start = int(inicial_sheet_residues[i]) - 1
            end = int(final_sheet_residues[i])
            lista_SS3[start:end] = ['E'] * (end - start)
            sheet_seq_cut = lista_SS[start:end]
            lista_seq_sheet.append(sheet_seq_cut)
            sheet_symbol = 'B' if (end - start) < 2 else 'E'
            lista_SS8[start:end] = [sheet_symbol] * (end - start)

            sheet_id = sheet_id_set[i]
            if sheet_id not in processed_sheets:
                # Cria uma nova lista para um novo grupo de folhas com o mesmo ID
                sheet_group = []
                for j in range(len(inicial_sheet_residues)):
                    if sheet_id_set[j] == sheet_id and Id_chain_sheet[j] == ID_CHAIN:
                        start_j = int(inicial_sheet_residues[j]) - 1
                        end_j = int(final_sheet_residues[j])
                        sheet_seq_cut_j = lista_SS[start_j:end_j]
                        sheet_group.append(sheet_seq_cut_j)
                # Adiciona o grupo à lista final e marca como processado
                lista_seq_sheet_group.append(sheet_group)
                processed_sheets.append(sheet_id)
    
    SS3 = ''.join(lista_SS3)
    SS8 = ''.join(lista_SS8)
    
    return SS3, SS8, lista_seq_helix, lista_seq_sheet, lista_seq_sheet_group
        
diretorio = r"C:/Users/lucas/Desktop/arquivos_PDB/CIF_arquivos"
for index, row in df.iterrows():
    id_prefix = row['ID']
    id_chain = row['ID_chain']
    SS3_carac = row['SS3_seq_carac']
    SS8_carac = row['SS8_seq_carac']
    seq_carac = row['seq_carac']
    arquivos =[f'{id_prefix}.cif']
    for arquivo in arquivos:
        caminho = os.path.join(diretorio,arquivo)
        if os.path.exists(caminho):
                new_SS3_carac, new_SS8_carac, lista_seq_helix, lista_seq_sheet, lista_seq_sheet_group = codigo_cif(caminho, id_chain, SS3_carac, SS8_carac, seq_carac)
                df.at[index, 'SS3_seq_carac'] = new_SS3_carac
                df.at[index, 'SS8_seq_carac'] = new_SS8_carac
                lista_seq_helix_global.extend(lista_seq_helix)
                lista_seq_sheet_global.extend(lista_seq_sheet)
                lista_seq_sheet_group_global.extend(lista_seq_sheet_group)

tamanhos_helix = [len(sublista_helix) for sublista_helix in lista_seq_helix_global]
distribuicao_helix = {}
for tamanho in tamanhos_helix:
    if tamanho in distribuicao_helix:
        distribuicao_helix[tamanho] += 1
    else:
        distribuicao_helix[tamanho] = 1

distribuicao_helix = OrderedDict(sorted(distribuicao_helix.items()))
print(len(distribuicao_helix.keys()))
comprimentos_helix = np.array(list(distribuicao_helix.keys()))
frequencias_helix = np.array(list(distribuicao_helix.values()))
data=pd.DataFrame(list(zip(comprimentos_helix,frequencias_helix)), columns=['comprimentos', 'frequencias'])

def trunc_gaussian_log_likelihood(params, data, a, b):
    mu, sigma = params
    if sigma <= 0:
        return np.inf
    
    comprimentos = data['comprimentos'].values
    frequencias = data['frequencias'].values
    
    # Calcular a log-verossimilhança
    log_likelihood = truncnorm.logpdf(comprimentos, (a - mu) / sigma, (b - mu) / sigma, loc=mu, scale=sigma)
    
    # Pesar a log-verossimilhança pelas frequências
    weighted_log_likelihood = np.sum(frequencias * log_likelihood)
    
    return -weighted_log_likelihood

def fit_trunc_gaussian(data, a, b, initial_params=(11, 7)):
    result = minimize(trunc_gaussian_log_likelihood, initial_params, args=(data, a, b), bounds=[(None, None), (1e-6, None)])
    
    if result.success:
        return result.x
    else:
        raise ValueError("A otimização falhou: " + result.message)

a, b = 3, 40 

try:
    mu_fit, sigma_fit = fit_trunc_gaussian(data, a, b)
    print(f"mu_fit: {mu_fit}, sigma_fit: {sigma_fit}")
except ValueError as e:
    print(e)
# tamanho_medio_helix, std_helix = norm.fit(np.repeat(comprimentos_helix, frequencias_helix))
# print(tamanho_medio_helix)
# # 3. Plotar o histograma
# plt.bar(comprimentos_helix, frequencias_helix, alpha=0.8, color='b', label='Dados do histograma')
# xmin, xmax = plt.xlim()
# x = np.linspace(0, 45, 150)
# p = norm.pdf(x, tamanho_medio_helix, std_helix) * sum(frequencias_helix)
# plt.plot(x, p, 'k', linewidth=2, color='red', label='Ajuste Gaussiano')
# plt.xlim(0, 60)
# #plt.ylim(0, 50)
# plt.xlabel('Número de resíduos')
# plt.ylabel('Frequência')
# plt.title('Distribuição de comprimento das hélices')
# plt.legend()
# plt.show()

# sm.qqplot(frequencias_helix, line ='s') 
# py.show() 

def trunc_gaussian(params, data, a, b):
    mu, sigma = params
    return -np.sum(truncnorm.logpdf(data, (a - mu) / sigma, (b - mu) / sigma, loc=mu, scale=sigma))




tamanhos_sheet = [len(sublista_sheet) for sublista_sheet in lista_seq_sheet_global]
distribuicao_sheet = {}
for tamanho in tamanhos_sheet:
    if tamanho in distribuicao_sheet:
        distribuicao_sheet[tamanho] += 1
    else:
        distribuicao_sheet[tamanho] = 1

x_min = 0
x_max = 26

# 1. Obter os dados
comprimentos_sheet = np.array(list(distribuicao_sheet.keys()))
frequencias_sheet = np.array(list(distribuicao_sheet.values()))

# 2. Ajustar a Truncada Normal aos dados
# Repetir os comprimentos de acordo com suas frequências para o ajuste
dados_sheet = np.repeat(comprimentos_sheet, frequencias_sheet)

# Definir os pontos de truncamento
lower, upper = 1, 26



# Calcular os parâmetros da distribuição normal truncada
mu, std = np.mean(dados_sheet), np.std(dados_sheet)
print(mu)
print(std)
a, b = (lower - mu) / std, (upper - mu) / std

# 3. Plotar o histograma
plt.bar(comprimentos_sheet, frequencias_sheet, alpha=0.6, color='b', label='Dados do histograma')

# 4. Plotar a curva ajustada
x = np.linspace(lower, upper, 140)
p = truncnorm.pdf(x, a, b, loc=5, scale=4) * (sum(frequencias_sheet)) #* (comprimentos[1] - comprimentos[0]))
plt.plot(x, p, 'k', linewidth=2, label='Ajuste Truncada Normal')

# Definir os limites do eixo x
plt.xlim(x_min, x_max)

# Adicionar legendas e labels
title = f'Fit results: mu = {mu:.2f}, std = {std:.2f}'
plt.title(title)
plt.xlabel('Número de resíduos')
plt.ylabel('Frequência')
plt.title('Distribuição de comprimento dos segmentos das folhas')
plt.legend()

plt.show()
            
        
comprimentos_sheet = np.array(list(distribuicao_sheet.keys()))
frequencias_sheet = np.array(list(distribuicao_sheet.values()))
tamanho_medio_sheet, std_sheet = norm.fit(np.repeat(comprimentos_sheet, frequencias_sheet))


plt.bar(comprimentos_sheet, frequencias_sheet, alpha=0.8, color='b', label='Dados do histograma')
xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 150)
p = norm.pdf(x, tamanho_medio_sheet, std_sheet) * sum(frequencias_sheet)
plt.plot(x, p, 'k', linewidth=2, color='red', label='Ajuste Gaussiano')
plt.xlim(0, 30)
plt.xlabel('Número de resíduos')
plt.ylabel('Frequência')
plt.title('Distribuição de comprimento dos segmentos das folhas-beta')
plt.legend()
plt.show()


tamanhos_sheet_group = [len(sublista_sheet_group) for sublista_sheet_group in lista_seq_sheet_group_global]
distribuicao_sheet_group = {}
for tamanho in tamanhos_sheet_group:
    if tamanho in distribuicao_sheet_group:
        distribuicao_sheet_group[tamanho] += 1
    else:
        distribuicao_sheet_group[tamanho] = 1

print(min(tamanhos_sheet_group))
plt.bar(distribuicao_sheet_group.keys(), distribuicao_sheet_group.values())
plt.xlabel('Número de segmentos')
plt.ylabel('Frequência')
plt.title('Distribuição do número de segmentos nas folhas-beta')
plt.show()
# Função para deixar todas as sequencias de mesmo tamanho, preenchendo com O (não tem aminoácido codificado com essa letra)
# Tamanho máximo das sequencias
max_seq = df['seq_carac'].str.len().max()
print(max_seq)
def padding_seq(seq, max_seq):
    return seq.ljust(max_seq,'O')

#Aplico a função nas colunas de sequencias de caracteres
df['seq_carac']= df['seq_carac'].apply(lambda seq: padding_seq(seq, max_seq))
df['SS3_seq_carac']= df['SS3_seq_carac'].apply(lambda seq: padding_seq(seq, max_seq))
df['SS8_seq_carac']= df['SS8_seq_carac'].apply(lambda seq: padding_seq(seq, max_seq))

# Função para codificação
def encode_sequence(sequence, encoding_dict):
    return [encoding_dict[char] for char in sequence if char in encoding_dict]

# Encoding dictionaries
amino_acid_encoding = {
    'C': [1, 1, 0, 0, 0], 'F': [1, 0, 1, 0, 0], 'I': [1, 0, 0, 1, 0], 'V': [1, 0, 0, 0, 1],
    'L': [0, 1, 1, 0, 0], 'W': [0, 1, 0, 1, 0], 'M': [0, 1, 0, 0, 1], 'H': [0, 0, 1, 1, 0],
    'Y': [0, 0, 1, 0, 1], 'A': [0, 0, 0, 1, 1], 'K': [-1, -1, 0, 0, 0], 'E': [-1, 0, -1, 0, 0],
    'Q': [-1, 0, 0, -1, 0], 'D': [-1, 0, 0, 0, -1], 'N': [0, -1, -1, 0, 0], 'P': [0, -1, 0, -1, 0],
    'R': [0, -1, 0, 0, -1], 'S': [0, 0, -1, -1, 0], 'T': [0, 0, -1, 0, -1], 'G': [0, 0, 0, -1, -1],
    'Z': [-1, 0, -1, 0, 0], 'B': [-1, 0, 0, 0, -1], 'X': [1, 1, 1, 1, 1], 'U': [1, 1, 0, 0, 0], 'O':[0,0,0,0,0]
}
### SS3 enconding, cuja estrutura indica
### (estruturado?, 0 , identificação de estrutura , 0 , estruturado?)
### estruturado? '1'-Sim '0'-Não
### identificação de estrutura: '1'-Hélice '0'-Não estruturado '-1'-Folha-Beta 
ss3_encoding = {
    'H': [1,0,1,0,1], 'C': [1,0,0,0,1], 'E': [1,0,-1,0,1], 'O':[0,0,0,0,0]
}
### SS8 enconding, cuja estrutura indica
### (estruturado?, 0 , identificação de estrutura , 0 , especificação da estrutura)
### estruturado? '1'-Sim '0'-Não
### identificação de estrutura: '1'-Hélice '0'-Não estruturado '-1'-Folha-Beta
### especificação da estrutura conforme abaixo: 
ss8_encoding = {
    'H': [1,0,1,0,1], 'G': [1,0,1,0,0], 'I': [1,0,1,0,-1], 'S': [1,0,0,0,1], 'T': [1,0,0,0,-1], 'L': [1,0,0,0,0],
    'E': [1,0,-1,0,1], 'B': [1,0,-1,0,-1], 'O':[0,0,0,0,0]
}

# Funções para aplicar no DataFrame
def encode_amino_acids(row):
    return encode_sequence(row['seq_carac'], amino_acid_encoding)

def encode_ss3(row):
    return encode_sequence(row['SS3_seq_carac'], ss3_encoding)

def encode_ss8(row):
    return encode_sequence(row['SS8_seq_carac'], ss8_encoding)

# Atualizando o DataFrame
df['seq_bin'] = df.apply(encode_amino_acids, axis=1)
df['SS3_seq_bin'] = df.apply(encode_ss3, axis=1)
df['SS8_seq_bin'] = df.apply(encode_ss8, axis=1)


X=np.array(df['seq_bin'])
y_SS3=np.array(df['SS3_seq_bin'])
y_SS8=np.array(df['SS8_seq_bin'])

# model =models.Sequential()
# model.add(layers.Conv1D(100,15,activation='tanh', padding='same', input_shape=(X.shape[1], X.shape[2])))
# model.add(layers.Conv1D(100,15,activation='tanh', padding='same'))
# model.add(layers.Conv1D(100,15,activation='tanh', padding='same'))
# # model.add(layers.Dense(128,activation='relu'))
# # model.add(layers.TimeDistributed(layers.Dense(len(estruturas_secundarias), activation='softmax')))

# # model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# # model.fit(X,y, epochs=10, batch_size=32, validation_split=0.1)

# test_loss, test_acc = model.evaluate(X,y)