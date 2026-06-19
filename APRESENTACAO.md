# Guia de Apresentação e Estudo — Mundo de Wumpus

Este documento serve para duas coisas:
1. **Estudar** o projeto inteiro do zero.
2. **Apresentar** para a professora, com um roteiro de quem fala o quê e o que
   mostrar na tela.

A ideia é que, lendo isto, qualquer um da dupla consiga responder perguntas
individuais sobre **qualquer parte** do projeto. Leia com calma, na ordem.

> Dica: tudo que está explicado aqui também está comentado no código, nos mesmos
> termos. Quando a professora apontar um arquivo, os comentários repetem estas
> explicações.

---

## 1. O que é o trabalho (em uma frase)

Um robô (o "agente") é colocado numa caverna em forma de grade NxN que ele
**não conhece**. Ele precisa achar o **ouro** e voltar pra saída **sem morrer**
para um **Wumpus** (monstro) nem cair num **poço**. Ele só enxerga a célula onde
está; o resto ele tem que **deduzir** pelas pistas.

As pistas (percepções):
- **Brisa** = tem um poço numa célula vizinha.
- **Cheiro** = tem um Wumpus numa célula vizinha.
- **Brilho** = tem ouro na célula atual.

O agente nunca anda no chute: cada passo tem uma **justificativa** que aparece
na tela.

---

## 2. Como rodar (a demonstração)

```bash
pip install -r requirements.txt

python main.py                         # jogo normal
python main.py --size 6 --seed 15      # mundo fixo, bom pra demo
python main.py --moving-wumpus         # Wumpus que anda (filtro de Bayes)
python main.py --agents 2 --mode coop  # dois agentes cooperando
python main.py --agents 3 --mode comp  # três agentes competindo
```

Teclas: `ESPAÇO` = um passo, `A` = automático, `+`/`-` = velocidade,
`H` = liga/desliga heatmap, `T` = revela o mundo (só pra explicar), `R` = novo
mundo, `N` = repete o mesmo mundo, `TAB`/`1`-`4` = troca o agente (multiagente),
`Q` = sair.

---

## 3. Mapa do código (qual arquivo faz o quê)

A regra de ouro do projeto: **a interface não pensa**. Toda a inteligência está
em `agent/`. A interface (`gui/`) só desenha o que o agente já decidiu. O mundo
real (`environment/`) é o "juiz" que conhece a verdade e aplica as regras.

```
environment/   -> a VERDADE do mundo (onde estão poços, wumpus, ouro)
   cell.py        uma célula (tem poço? wumpus? ouro? brisa? cheiro?)
   generator.py   sorteia o mundo garantindo início seguro e solucionável
   world.py       guarda o estado do jogo e aplica as regras (andar, atirar...)
   multiworld.py  versão compartilhada do mundo para vários agentes

agent/         -> o CÉREBRO (nenhum desenho aqui)
   knowledge_base.py  a memória do agente (o que ele sabe/deduziu)
   inference.py       o raciocínio: 5 regras lógicas + cálculo de probabilidade
   tracker.py         filtro de Bayes para o Wumpus que se move
   planner.py         escolhe para onde ir e calcula a rota (usa o A*)
   agent.py           junta tudo: perceber -> raciocinar -> decidir -> agir
   coordinator.py     organiza vários agentes (cooperativo/competitivo)

search/        -> algoritmos clássicos de busca
   astar.py      A* (acha o caminho mais curto)
   bfs.py        BFS (busca em largura, usado pra alcançabilidade)

gui/           -> interface gráfica (pygame)
   sprites.py     desenha agente, ouro, poço, wumpus (formas, sem imagens)
   panels.py      painéis de texto (conhecimento, riscos, estatísticas)
   game_window.py a janela e os controles
   multi_window.py a janela do modo com vários agentes

tests/         -> testes que provam que o agente funciona certo
main.py        -> ponto de entrada (lê as opções e abre a janela)
```

Isso já responde ao critério **"separação ambiente / agente / inferência /
interface"** que a professora valoriza.

---

## 4. Os conceitos de IA, um por um

### 4.1 Base de conhecimento (arquivo `agent/knowledge_base.py`)

É a **memória** do agente. Ela guarda, em conjuntos separados (e que aparecem na
tela em tempo real):

- `visited_cells` — células onde já pisei.
- `safe_cells` — células que **deduzi** serem seguras.
- `possible_pits` / `possible_wumpus` — onde **pode** ter perigo.
- `confirmed_pits` / `confirmed_wumpus` — onde **com certeza** tem perigo.
- `frontier_cells` — a "borda": células ainda não visitadas mas vizinhas de
  alguma visitada (são as candidatas a explorar).
- `pit_prob` / `wumpus_prob` — a **probabilidade** de perigo de cada célula.
- `decision_history` — a lista de todas as decisões com justificativa (serve
  para os logs e para o replay).

O agente **não** tem o mapa. Ele só tem isto, que vai construindo sozinho.

### 4.2 Das percepções para o conhecimento

Quando o agente entra numa célula, ele anota o que sentiu (brisa? cheiro?
brilho?) em `observations`. Depois roda o **mecanismo de inferência** para
transformar essas pistas em conclusões.

### 4.3 Mecanismo de inferência — as 5 regras (arquivo `agent/inference.py`)

São regras de **lógica** simples, exatamente as do enunciado:

- **Regra 1:** célula visitada **sem brisa** => todos os vizinhos **não têm
  poço**.
- **Regra 2:** célula visitada **sem cheiro** => todos os vizinhos **não têm
  wumpus**.
- **Regra 3:** célula **com brisa** => cada vizinho desconhecido **pode ter
  poço** (vira "possível poço").
- **Regra 4:** célula **com cheiro** => cada vizinho desconhecido **pode ter
  wumpus**.
- **Regra 5 (combinar evidências):** se uma célula com brisa tem **um único**
  vizinho desconhecido que ainda pode ter poço, então esse vizinho **com certeza
  é um poço** (não tem outra explicação para a brisa). Mesma ideia para o cheiro
  e o wumpus.

Uma célula entra em `safe_cells` quando ficou provado que ela **não tem poço E
não tem wumpus**.

**Exemplo:** estou em (0,0) e não sinto brisa nem cheiro. Pela Regra 1 e 2, as
células (1,0) e (0,1) são seguras. Vou para (1,0), sinto brisa. Pela Regra 3,
(2,0) e (1,1) viram "possível poço". Se mais tarde eu provar que (1,1) é segura,
sobra só (2,0) para explicar a brisa: pela Regra 5, (2,0) **é** um poço.

### 4.4 Sistema de risco — probabilidade por "contagem de modelos"

Às vezes a lógica não basta (tem brisa, mas dois vizinhos ainda podem ter poço).
Aí o agente calcula uma **probabilidade** de cada célula ter poço, e escolhe a de
menor risco. O método se chama **contagem de modelos** (model counting), e é o
método clássico do livro do Russell & Norvig.

**Como funciona (intuição):** eu não sei onde estão os poços, mas sei as regras.
Então eu **imagino todos os mundos possíveis** (todas as formas de espalhar poços
nas células incertas) e **jogo fora** os que quebram alguma regra (uma brisa sem
poço vizinho que a explique). Sobram os "mundos válidos". A probabilidade de poço
de uma célula é: **em que fração desses mundos válidos ela tem poço?**

Cada mundo ainda tem um **peso**: mundos com muitos poços são menos prováveis
(uso a probabilidade a priori de poço). A conta final é uma média ponderada.

**Exemplo bem pequeno:** uma brisa diz que pelo menos uma de duas células, A ou
B, tem poço. Os mundos válidos são: só A, só B, ou A e B. Se A e B têm a mesma
chance, A aparece com poço em 2 dos 3 casos => probabilidade ~2/3. Pronto, o
agente sabe que A e B são arriscadas e prefere uma célula totalmente segura.

> No código isso está na função `_model_count`. Para o Wumpus que se move usamos
> uma técnica diferente (filtro de Bayes, ver 4.8), porque aí a posição muda no
> tempo.

A célula recebe um **risco combinado** = chance de ter poço **ou** wumpus
(`knowledge_base.risk_of`). Isso vira o **heatmap** (verde = seguro, amarelo =
médio, vermelho = perigoso).

### 4.5 Planejamento de caminho — A* (arquivo `search/astar.py`)

Depois de escolher **para onde** ir, o agente precisa do **caminho**. Usamos o
**A***, que acha o caminho mais curto.

O A* sempre expande primeiro a célula mais promissora, medida por:

```
f = g + h
g = quanto já andei de verdade até aqui
h = estimativa otimista do que falta (distância de Manhattan até o destino)
```

A distância de Manhattan (somar a diferença de linhas e colunas) **nunca chuta
mais do que o real** numa grade. Isso é uma "heurística admissível", e é o que
garante que o A* ache o caminho ótimo. O agente só deixa o A* andar por células
**seguras** (ele passa um filtro `passable`). Para o retorno ao início é a mesma
coisa: A* de onde está até (0,0).

> Curiosidade que pode ser perguntada: BFS (em `search/bfs.py`) é o A* com h = 0.
> Ou seja, o A* é uma versão "mais esperta" da busca em largura.

### 4.6 Como cada ação é tomada (arquivo `agent/agent.py`, método `_decide_and_act`)

A cada turno o agente desce esta **lista de prioridade** e faz a **primeira**
coisa que se aplica (por isso ele nunca é aleatório):

1. **Tem brilho?** Pega o ouro (é o objetivo, +1000).
2. **(Wumpus móvel) Crença alta numa direção?** Atira a flecha proativamente.
3. **Já tenho o ouro?** Planejo a volta até (0,0) e saio.
4. **Tenho um tiro planejado e estou alinhado com o alvo?** Atiro.
5. **Tenho um caminho seguro já traçado?** Dou o próximo passo dele.
6. **Escolho a célula SEGURA mais perto que ainda não visitei** (A* decide a
   rota e a distância).
7. **Sem nenhuma célula segura nova?** Tento usar a flecha para matar um Wumpus
   provável e abrir caminho.
8. **Ainda travado?** Arrisco: vou para a célula de **menor risco**, mas só se o
   risco estiver abaixo de um limite (o "orçamento de risco", hoje 35%). Isso
   evita que o agente desista cedo demais: em vez de voltar pra casa, ele dá um
   passo calculado na célula menos arriscada para continuar rumo ao ouro.
9. **Sem nada disso?** (todas as opções acima de 35% de risco) Volto para (0,0)
   e saio para não perder pontos com uma aposta ruim.

O ciclo completo de um turno é: **perceber** (o que sinto aqui) -> **inferir**
(atualizar a base de conhecimento) -> **decidir** (a lista acima) -> **agir** e
**registrar a justificativa**.

### 4.7 Sistema de flecha

O agente tem flecha(s) para matar o Wumpus. No modo estático, ele se posiciona
numa célula segura alinhada (mesma linha/coluna) com o Wumpus mais provável e
atira, mas só por um "corredor" de células seguras (assim, se ouvir o grito,
tem certeza de quem morreu). Matar o Wumpus apaga o cheiro e abre caminho.

### 4.8 Wumpus que se movimenta — filtro de Bayes (arquivo `agent/tracker.py`)

Esta é a parte mais avançada. Se o Wumpus **anda**, a dedução "essa célula é
livre de Wumpus" **deixa de valer com o tempo** (ele pode voltar pra lá). Então
trocamos a lógica fixa por um **mapa de crença**: um número em cada célula
dizendo "qual a chance do Wumpus estar AQUI agora". Isso é um **filtro de Bayes**
(também chamado de HMM / occupancy grid). Ele tem dois passos que se repetem:

- **Predição:** quando o Wumpus se move, a certeza "borra". Se eu achava que ele
  estava numa célula, agora a crença se espalha: parte fica (ele pode ter ficado
  parado) e parte vai para os vizinhos. Conceito: a incerteza aumenta.
- **Correção:** uso a percepção atual. Se **não** sinto cheiro, zero a crença dos
  meus vizinhos (ele não está colado em mim agora). Se **sinto** cheiro, aumento
  a crença nos vizinhos (ele está em um deles).

Esse mapa vira o heatmap e o marcador **`?`** (onde o agente acha que o Wumpus
está). O agente é **antecipatório**: além de olhar onde o Wumpus está agora, ele
olha para onde ele **pode ir no próximo passo**, e evita entrar lá (assim não cai
em emboscada). A flecha vira até **sensor**: se ele atira e **erra**, conclui que
não há Wumpus naquele corredor naquele instante e atualiza a crença.

> Importante: o raciocínio sobre **poços** continua 100% lógico mesmo aqui,
> porque poço **não anda**. Só o Wumpus é tratado com probabilidade no tempo.

### 4.9 Vários agentes — cooperativo e competitivo (arquivos `agent/coordinator.py` e `environment/multiworld.py`)

Vários robôs na mesma caverna. Reaproveitamos o **mesmo agente** sem mudá-lo:
cada um recebe uma "visão do mundo" (`AgentView`) que parece um mundo normal,
mas por baixo todos dividem a mesma verdade (mesmos poços/wumpus e **um único
ouro**).

- **Cooperativo:** o time **divide o conhecimento**. O que um descobre (pistas e
  células já exploradas) entra na memória de todos. Resultado: exploram mais
  rápido e não repetem trabalho. O time vence se **qualquer** um sair com o ouro.
  Nos nossos testes, cooperando eles pegam o ouro em ~30 a 40% menos rodadas.
- **Competitivo:** cada um por si, todos correndo pelo **mesmo** ouro. Vence quem
  sair da caverna com ele.

Funciona junto com o Wumpus móvel: cada agente tem o seu próprio filtro de Bayes,
e um agente pode morrer se um Wumpus andar para cima dele.

---

## 5. Roteiro de apresentação (sugestão de ordem e quem fala)

Divida as falas entre a dupla. Sugestão de 8 a 10 minutos:

1. **Abertura (30s):** "Implementamos um agente baseado em conhecimento para o
   Mundo de Wumpus, em Python com pygame." Mostrar a janela aberta.
2. **O ambiente (1 min):** explicar a grade, poços, Wumpus, ouro, e as 3
   percepções. Apertar `T` para revelar o mundo e mostrar que existe a "verdade",
   depois apertar `T` de novo para esconder (o agente não vê isso).
3. **A base de conhecimento (1 min):** apontar o painel lateral com os conjuntos
   (seguras, possíveis perigos, confirmados) atualizando a cada passo.
4. **Inferência (2 min):** dar alguns passos com `ESPAÇO` e ler em voz alta a
   justificativa de cada decisão. Mostrar uma dedução das 5 regras acontecendo.
5. **Risco e heatmap (1 min):** apertar `H`, mostrar as cores e explicar a
   probabilidade (contagem de modelos, seção 4.4).
6. **A\* e o ouro (1 min):** deixar no automático (`A`) até pegar o ouro e voltar.
   Explicar que a rota de ida e a volta usam A*.
7. **Complexidade extra 1 — Wumpus móvel (1 min):** abrir
   `python main.py --moving-wumpus`, mostrar o `?` e o heatmap seguindo o Wumpus,
   explicar o filtro de Bayes (seção 4.8) e o tiro da flecha.
8. **Complexidade extra 2 — multiagentes (1 min):** abrir
   `python main.py --agents 2 --mode coop` e depois `--mode comp`, mostrar o
   placar e a troca de agente com `TAB`.
9. **Resultados e fechamento (1 min):** citar os testes (seção 7) e as
   dificuldades (seção 8).

Durante a demo, **sempre** ligue as decisões à tela: "olha, ele foi para essa
célula porque o painel diz que ela é segura e é a mais perto".

---

## 6. Perguntas que a professora pode fazer (e respostas prontas)

**P: Onde fica guardado o conhecimento do agente?**
R: Na classe `KnowledgeBase` (`agent/knowledge_base.py`), em conjuntos separados:
visitadas, seguras, possíveis perigos, perigos confirmados, fronteira, mais os
mapas de probabilidade e o histórico de decisões.

**P: Como o agente decide para onde ir?**
R: Por uma lista de prioridade (seção 4.6): primeiro segurança, depois menor
risco, depois flecha, e só arrisca dentro de um limite. Nunca é aleatório, toda
ação tem justificativa.

**P: Como vocês calculam a probabilidade de perigo?**
R: Contagem de modelos: enumeramos todos os mundos possíveis que respeitam as
pistas (brisas), pesamos cada um e vemos em que fração deles cada célula tem
poço. Está em `inference._model_count`.

**P: Que algoritmo de busca vocês usam? Por que A*?**
R: A* (`search/astar.py`). Porque ele acha o caminho **mais curto** usando
f = g + h, com h = distância de Manhattan, que é admissível (nunca superestima),
garantindo otimalidade. BFS seria o A* com h = 0.

**P: O agente pode "trapacear" e ver o mapa?**
R: Não. Ele só recebe as percepções da célula atual (`world.current_percepts`).
Os ícones de poço/wumpus só aparecem quando ele **deduz** o perigo, ou no fim de
jogo quando revelamos a verdade.

**P: Como garante que a posição inicial é segura e o mundo é resolvível?**
R: No gerador (`environment/generator.py`): a casa inicial e os vizinhos nunca
recebem perigo, e só aceitamos um mundo se existir caminho não-letal até o ouro
(senão sorteamos de novo).

**P: O que muda quando o Wumpus se movimenta?**
R: A dedução fixa não vale mais para o Wumpus, então usamos um filtro de Bayes
(predição + correção, seção 4.8) que estima a posição dele a cada turno. Poços
continuam tratados por lógica, porque não se movem.

**P: Como funciona a cooperação entre agentes?**
R: Eles compartilham as observações e as células já exploradas, então todos
raciocinam com a informação do time. Isso acelera a exploração. Está em
`coordinator._share_knowledge`.

**P: O agente sempre vence?**
R: Não, e isso é honesto: às vezes o ouro só é alcançável passando por uma célula
de risco, e o agente faz uma aposta calculada. O que **garantimos** (e testamos)
é que ele **nunca morre numa célula que ele mesmo classificou como segura**.

**P: Vocês usaram aprendizado de máquina (Q-Learning)?**
R: Não usamos aprendizado por reforço; nosso agente é **baseado em conhecimento e
probabilidade** (lógica + Bayes + busca). É uma abordagem diferente e também
prevista no enunciado.

---

## 7. Resultados (o que medimos)

Temos testes automáticos em `tests/` que rodam o agente em centenas de mundos:

- **Segurança (o mais importante):** em 400+ mundos, o agente **nunca** morreu
  numa célula que tinha classificado como segura. Ou seja, a inferência está
  correta. (`tests/test_invariants.py`)
- **Desempenho estático:** alta taxa de obtenção do ouro em mundos pequenos e
  pontuação média positiva. (`tests/test_headless.py`)
- **Wumpus móvel:** pontuação média positiva mesmo com o monstro andando (ex.:
  ~600 em 6x6). (`tests/test_moving.py`)
- **Multiagente:** cooperar pega o ouro em ~30 a 40% menos rodadas que competir.
  (`tests/test_multi.py`)

Rodar os testes:
```bash
python tests/test_invariants.py
python tests/test_headless.py
python tests/test_moving.py
python tests/test_multi.py
```

---

## 8. Dificuldades encontradas (item exigido na entrega)

- **Calcular probabilidade certa, não chute:** a parte difícil foi a contagem de
  modelos. A solução foi enumerar só as células incertas da fronteira (não o
  mapa todo) e limitar o tamanho para o jogo não travar.
- **Bug com dois Wumpus na mesma linha:** a flecha matava o Wumpus **mais perto**,
  mas o agente "achava" que tinha matado o que mirou e morria depois. Corrigimos
  só creditando a morte quando o corredor do tiro estava comprovadamente limpo.
- **Wumpus que anda quebra a lógica:** tivemos que trocar a dedução fixa por um
  filtro de Bayes e fazer o agente pensar **um passo à frente** para não cair em
  emboscada.
- **Vários agentes sem reescrever o agente:** resolvemos criando uma "visão do
  mundo" por agente, então o mesmo cérebro funciona sozinho ou em grupo.

---

## 9. Onde cada critério de avaliação aparece

| Critério (peso) | Onde mostramos |
|---|---|
| Funcionamento do ambiente (2) | `environment/`, geração automática e regras |
| Agente inteligente (3) | `agent/agent.py`, a lista de decisão |
| Uso de conceitos de IA (2) | inferência lógica, probabilidade, busca, Bayes |
| Complexidade do agente (2) | risco, flecha, filtro de Bayes, multiagente |
| Complexidade do ambiente (2) | múltiplos Wumpus, Wumpus móvel, tamanhos |
| Base de conhecimento (2) | `agent/knowledge_base.py` (no painel em tempo real) |
| Mecanismo de inferência (2) | `agent/inference.py` (5 regras + model counting) |
| Interface gráfica (3) | `gui/` (heatmap, sprites, painéis, animação, placar) |
| Apresentação (2) | este roteiro + demonstração ao vivo |
