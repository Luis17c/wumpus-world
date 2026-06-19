# Mundo de Wumpus — Agente Baseado em Conhecimento

Implementação de um **agente inteligente autônomo** para o Mundo de Wumpus, com
foco em demonstrar conceitos de Inteligência Artificial: base de conhecimento
explícita, inferência lógica, raciocínio probabilístico, planejamento com busca
e uma interface gráfica rica que torna todo o raciocínio visível.

> 📚 Para estudar o projeto do zero e preparar a apresentação (explicação simples
> de cada algoritmo, roteiro de demonstração e perguntas/respostas prováveis),
> veja **[APRESENTACAO.md](APRESENTACAO.md)**.

## Destaques de IA

| Conceito | Onde está | Resumo |
|---|---|---|
| Base de conhecimento explícita | `agent/knowledge_base.py` | Conjuntos `visited`, `safe`, `possible_pits/wumpus`, `confirmed_pits/wumpus`, `frontier`, histórico de decisões. |
| Inferência lógica (5 regras) | `agent/inference.py` | Propaga segurança na ausência de brisa/cheiro; marca possíveis perigos; confirma por candidato único (Regra 5). |
| Raciocínio probabilístico exato | `agent/inference.py` | **Contagem de modelos** sobre a fronteira (Russell & Norvig): enumera configurações de perigo consistentes com as observações e marginaliza P(poço) e P(wumpus) por célula. |
| Planejamento | `agent/planner.py`, `search/astar.py` | **A\*** com heurística de Manhattan (admissível) para rota até o ouro e retorno; custo penaliza risco. |
| Decisão sob incerteza | `agent/agent.py` | Prioriza seguro → menor risco dentro de orçamento → uso de flecha → desistência segura. Toda ação é justificada. |
| Sistema de flecha | `agent/agent.py` | Posiciona-se em célula segura alinhada e abate o Wumpus mais provável para desbloquear caminhos. |
| Múltiplos Wumpus / flechas | configurável | `--wumpus N --arrows M`. |
| **Wumpus móvel (HMM / filtro de Bayes)** | `agent/tracker.py` | Variante com Wumpus que se movimenta: a posição é estimada por um **filtro Bayesiano recursivo** (occupancy grid) com *predição* (difusão pelo modelo de movimento) e *correção* (evidência de cheiro), mais gating **antecipatório** de 1 passo para evitar emboscadas. O raciocínio sobre poços segue lógico e sound. |
| **Multiagente: cooperativo e competitivo** | `agent/coordinator.py`, `environment/multiworld.py` | Vários agentes num mundo compartilhado. **Cooperativo**: a equipe **compartilha conhecimento** (observações + células exploradas), explorando mais rápido e com divisão natural do território. **Competitivo**: agentes independentes disputam o ouro único. Reusa o mesmo agente sem modificá-lo (cada um recebe uma `AgentView`). |
| Interface, heatmap, logs, replay | `gui/` | Tabuleiro colorido por conhecimento, heatmap de risco, painel de KB em tempo real, estatísticas e replay determinístico. |

## Instalação

```bash
pip install -r requirements.txt
```

## Execução

```bash
python main.py                          # mundo 10x10, 2 wumpus móveis, coop 2 agentes
python main.py --size 8 --wumpus 2      # maior, com 2 wumpus
python main.py --size 6 --seed 15       # mundo reprodutível (boa demonstração)
python main.py --size 4 --seed 0 --auto # inicia em modo automático
python main.py --size 6 --moving-wumpus # Wumpus se movimenta (filtro Bayesiano)
python main.py --moving-wumpus --wumpus-interval 4 --wumpus-stay 0.4
```

### Multiagente (cooperativo / competitivo)

```bash
python main.py --agents 2 --mode coop              # 2 agentes cooperando
python main.py --agents 3 --mode comp --size 8 --wumpus 2   # 3 agentes competindo
```

Com `--agents N` (N ≥ 2) abre a interface multiagente: todos os agentes aparecem
coloridos no mesmo tabuleiro, há um **placar** com score/status de cada um, e o
painel lateral mostra o **raciocínio do agente selecionado** (alterne com `TAB`
ou teclas `1`–`4`; o tabuleiro é colorido pela KB desse agente).

* **`--mode coop`** — equipe cooperativa: o conhecimento é compartilhado entre os
  membros (observações e células já exploradas), então a equipe cobre o mapa
  mais rápido e evita reexplorar o mesmo lugar. A equipe vence se **qualquer**
  agente sair com o ouro. Nos testes, a cooperação pega o ouro em ~30–40% menos
  rodadas que a competição.
* **`--mode comp`** — competição: cada agente raciocina sozinho e todos disputam
  o **ouro único**; vence quem sair da caverna com ele.

O multiagente também combina com **`--moving-wumpus`**: o Wumpus se move num
relógio global (uma vez por rodada) e **cada agente mantém seu próprio filtro
Bayesiano**; agentes alcançados por um Wumpus em movimento morrem. No modo
cooperativo, o conhecimento de **poços** (estático) continua sendo compartilhado
de forma sound, enquanto a localização do Wumpus é rastreada por agente.

```bash
python main.py --agents 2 --mode coop --moving-wumpus
python main.py --agents 3 --mode comp --moving-wumpus --size 8 --wumpus 2
```

### Wumpus móvel

Com `--moving-wumpus`, o(s) Wumpus passa(m) a se deslocar pela caverna a cada
`--wumpus-interval` turnos (ficando parados com probabilidade `--wumpus-stay`).
Isso quebra a hipótese de mundo estático: "livre de Wumpus" deixa de ser uma
dedução permanente. O agente então **rastreia a posição do Wumpus com um filtro
de Bayes** (visível no heatmap, que passa a mostrar a crença dinâmica) e decide
de forma **antecipatória**, evitando células para as quais o Wumpus pode se
mover no próximo turno. O raciocínio sobre poços continua puramente lógico e
correto (poços não se movem).

As células de maior crença recebem um marcador **`?`** (com o percentual e
tamanho/opacidade proporcionais à probabilidade) — é literalmente "onde o agente
acha que o Wumpus está" naquele instante, atualizado a cada turno.

O agente usa a **flecha de forma oportunista**: quando a crença numa direção
cardeal ultrapassa um limiar, ele dispara proativamente para eliminar o Wumpus
(tornando o resto da exploração mais seguro). Se errar, a flecha funciona como
**sensor** — o agente conclui que não há Wumpus naquele raio no instante e
atualiza a crença (sem desperdiçar flechas repetindo o disparo).

### Controles

| Tecla | Ação |
|---|---|
| `ESPAÇO` | Avança um passo de raciocínio |
| `A` | Liga/desliga modo automático |
| `+` / `-` | Velocidade do modo automático |
| `H` | Liga/desliga heatmap de risco |
| `T` | Revela o mundo verdadeiro (debug) |
| `R` | Gera um novo mundo aleatório |
| `N` | Reinicia o mesmo mundo (replay determinístico) |
| `Q` / `ESC` | Sair |

### Cores das células

- **Azul** — visitada
- **Verde** — segura (inferida, ainda não visitada)
- **Amarelo → Vermelho** — risco crescente (heatmap probabilístico)
- Ícones de poço/wumpus aparecem apenas quando **confirmados** pela inferência
  (o agente nunca "trapaceia" olhando o mundo).

## Arquitetura

```
main.py                 # entrada / CLI
environment/            # a "verdade" do mundo e suas regras
    cell.py             # célula (poço, wumpus, ouro, percepções)
    generator.py        # geração procedural solucionável
    world.py            # estado do jogo, ações, percepções
    multiworld.py       # verdade compartilhada + visão por agente (multiagente)
agent/                  # o cérebro (nenhuma lógica de IA na GUI)
    knowledge_base.py   # memória simbólica + probabilística explícita
    inference.py        # regras lógicas + contagem de modelos
    tracker.py          # filtro Bayesiano de localização (Wumpus móvel)
    coordinator.py      # orquestra multiagente (cooperativo/competitivo)
    planner.py          # seleção de alvos e rotas (A*)
    agent.py            # ciclo perceber→inferir→planejar→agir
search/                 # algoritmos de busca
    astar.py            # A* (ótimo, heurística admissível)
    bfs.py              # BFS (alcançabilidade / comparação didática)
gui/                    # interface pygame
    sprites.py          # desenho procedural dos elementos
    panels.py           # painéis de KB, riscos, estatísticas, logs
    game_window.py      # render loop e controles
tests/                  # verificação headless e invariantes
```

## Testes

```bash
python tests/test_headless.py     # estatísticas de desempenho em vários mundos
python tests/test_invariants.py   # garante que o agente nunca morre em célula 'segura'
python tests/test_moving.py       # valida o modo de Wumpus móvel (filtro + poços sound)
python tests/test_multi.py        # multiagente: coop vs comp, poços sound, termina
```

O teste de invariantes confirma a **correção da inferência**: em centenas de
mundos, o agente jamais morre ao entrar numa célula que classificou como segura.
Mortes ocorrem apenas em apostas conscientes de risco calculado (registradas no
log), quando não há alternativa segura para alcançar o ouro.

## Como o agente "pensa" (resumo do ciclo)

1. **Percebe** brisa/cheiro/brilho na célula atual e grava na KB.
2. **Infere**: aplica as 5 regras lógicas e recomputa as probabilidades de poço
   e wumpus por contagem de modelos sobre a fronteira.
3. **Decide** com justificativa: pega o ouro se houver brilho; senão explora a
   célula segura mais próxima (A\*); sem células seguras, considera disparar uma
   flecha ou assumir o menor risco dentro do orçamento; em último caso, retorna
   à origem e sai para preservar a pontuação.
4. **Age** e registra a decisão no histórico (logs explicáveis + replay).
