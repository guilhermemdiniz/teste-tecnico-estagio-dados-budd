"""
Valida as entregas do teste antes de enviar. Só usa a biblioteca padrão do Python.

    python validar.py

Confere:
  entregas/previsoes_teste.csv  → uma chance (0 a 1) para cada promoção de dados/pares_teste.csv
  entregas/plano.csv            → todas as regras do plano de promoções, o custo esperado
                                  e os clientes esperados por estabelecimento (com as SUAS chances)
"""
import csv
import math
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(AQUI, 'dados')
ENTREGAS = os.path.join(AQUI, 'entregas')

RAIO_KM = 5.0
LIMITE_POR_CLIENTE = 5
MINIMO_CLIENTES = 20
CUSTO_ENVIO_CENTAVOS = 100  # R$ 1,00 por promoção enviada (mensagem)

erros = []


def ler(caminho):
    with open(caminho, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def chance(valor, onde):
    try:
        v = float(valor)
    except (TypeError, ValueError):
        erros.append(f'{onde}: chance "{valor}" não é número')
        return None
    if not 0 <= v <= 1:
        erros.append(f'{onde}: chance {v} fora de 0 a 1')
        return None
    return v


estabelecimentos = {e['estabelecimento_id']: e for e in ler(os.path.join(DADOS, 'estabelecimentos.csv'))}
cardapio = {p['produto_id']: p for p in ler(os.path.join(DADOS, 'cardapio.csv'))}
clientes = {c['cliente_id']: c for c in ler(os.path.join(DADOS, 'clientes.csv'))}

# ── 1. Previsões do modelo ───────────────────────────────────────────────────
print('1) Previsões do modelo (entregas/previsoes_teste.csv)')
caminho = os.path.join(ENTREGAS, 'previsoes_teste.csv')
if not os.path.exists(caminho):
    erros.append('falta entregas/previsoes_teste.csv')
else:
    esperados = {p['promocao_id'] for p in ler(os.path.join(DADOS, 'pares_teste.csv'))}
    previsoes = ler(caminho)
    vistos = set()
    for i, p in enumerate(previsoes, start=2):
        pid = p.get('promocao_id')
        if pid not in esperados:
            erros.append(f'previsoes_teste.csv linha {i}: promocao_id "{pid}" não está em pares_teste.csv')
        if pid in vistos:
            erros.append(f'previsoes_teste.csv linha {i}: promocao_id "{pid}" repetido')
        vistos.add(pid)
        chance(p.get('chance_retirada'), f'previsoes_teste.csv linha {i}')
    faltando = esperados - vistos
    if faltando:
        erros.append(f'previsoes_teste.csv: faltam {len(faltando)} promoções (ex.: {sorted(faltando)[:3]})')
    print(f'   {len(previsoes)} previsões lidas')

# ── 2. Plano de promoções ────────────────────────────────────────────────────
print('2) Plano de promoções (entregas/plano.csv)')
caminho = os.path.join(ENTREGAS, 'plano.csv')
if not os.path.exists(caminho):
    erros.append('falta entregas/plano.csv')
else:
    plano = ler(caminho)
    por_cliente, pares = {}, set()
    esperado_por_est = {e: 0.0 for e in estabelecimentos}
    custo = 0.0
    for i, l in enumerate(plano, start=2):
        onde = f'plano.csv linha {i}'
        c, e, p = l.get('cliente_id'), l.get('estabelecimento_id'), l.get('produto_id')
        if c not in clientes:
            erros.append(f'{onde}: cliente "{c}" não existe'); continue
        if e not in estabelecimentos:
            erros.append(f'{onde}: estabelecimento "{e}" não existe'); continue
        if p not in cardapio:
            erros.append(f'{onde}: produto "{p}" não existe'); continue
        prod = cardapio[p]
        if prod['estabelecimento_id'] != e:
            erros.append(f'{onde}: produto {p} não é do cardápio de {e}')
        if prod['elegivel_promocao'] != '1':
            erros.append(f'{onde}: produto {p} não é elegível para promoção')
        cli, est = clientes[c], estabelecimentos[e]
        d = haversine_km(float(cli['latitude']), float(cli['longitude']), float(est['latitude']), float(est['longitude']))
        if d > RAIO_KM:
            erros.append(f'{onde}: {c} está a {d:.2f} km de {e} (máximo {RAIO_KM:g} km)')
        if (c, e) in pares:
            erros.append(f'{onde}: {c} já recebeu promoção de {e} (máximo 1 por estabelecimento)')
        pares.add((c, e))
        por_cliente[c] = por_cliente.get(c, 0) + 1
        ch = chance(l.get('chance_retirada'), onde)
        if ch is not None:
            esperado_por_est[e] += ch
            custo += ch * int(prod['preco_centavos']) + CUSTO_ENVIO_CENTAVOS
    for c, n in por_cliente.items():
        if n > LIMITE_POR_CLIENTE:
            erros.append(f'plano.csv: {c} recebeu {n} promoções (máximo {LIMITE_POR_CLIENTE})')
    abaixo = {e: v for e, v in esperado_por_est.items() if v < MINIMO_CLIENTES - 1e-9}
    for e, v in sorted(abaixo.items()):
        erros.append(f'plano.csv: {e} ({estabelecimentos[e]["nome"]}) tem {v:.2f} clientes esperados (mínimo {MINIMO_CLIENTES})')
    print(f'   {len(plano)} promoções para {len(por_cliente)} clientes')
    reais = f'{custo / 100:,.2f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
    print(f'   custo esperado (produtos retirados + R$ 1,00 por envio, com as suas chances): R$ {reais}')
    print(f'   estabelecimentos com {MINIMO_CLIENTES}+ clientes esperados: {len(estabelecimentos) - len(abaixo)} de {len(estabelecimentos)}')

print()
if erros:
    print(f'❌ {len(erros)} problema(s):')
    for e in erros[:50]:
        print('   -', e)
    if len(erros) > 50:
        print(f'   … e mais {len(erros) - 50}')
    sys.exit(1)
print('✅ Entregas no formato certo e plano dentro das regras.')