import heapq
from typing import List, Tuple

a = 1664525
c = 1013904223
M = 2**32
_previous = 0
_random_left = 0

def reset_random(seed: int, count: int):
    """Reinicia o LCG com semente e quantidade de números a consumir."""
    global _previous, _random_left
    _previous = seed & 0xFFFFFFFF
    _random_left = int(count)

def next_u01() -> float:
    """Próximo U(0,1). Lança exceção se acabar."""
    global _previous, _random_left
    if _random_left <= 0:
        raise RuntimeError("Acabaram os números pseudoaleatórios (LCG).")
    _previous = (a * _previous + c) % M
    _random_left -= 1
    return (_previous + 1) / (M + 2)

def uniform(a_: float, b_: float) -> float:
    """U(a, b) usando o LCG acima."""
    u = next_u01()
    return a_ + (b_ - a_) * u

class Fila:
    """
    Representa uma fila G/G/c/K onde:
      - servers = número de servidores (c)
      - capacity = capacidade TOTAL do sistema (em atendimento + na fila)
      - status = número atual de clientes no sistema (0..capacity)
    Importante: status inclui os que estão em serviço.
    """
    def __init__(self, servers: int, capacity: int, name: str):
        self.servers = servers
        self.capacity = capacity
        self.status = 0
        self.loss = 0 
        self.time_in_state: List[float] = [0.0] * (capacity + 1)
        self.name = name

    def can_enter(self) -> bool:
        return self.status < self.capacity

    def enter(self):
        self.status += 1

    def out(self):
        self.status -= 1

    def has_free_server(self) -> bool:
        return self.status <= self.servers

    def has_busy_server(self) -> bool:
        return self.status >= self.servers

CHEGADA_F1 = 1
PASSAGEM    = 2  
SAIDA_F2    = 3

class SimuladorTandem:
    def __init__(
        self,
        servers1: int, cap1: int, serv1_min: float, serv1_max: float, #fila 1
        servers2: int, cap2: int, serv2_min: float, serv2_max: float, #fila2
        ch_min: float, ch_max: float, #chegadas externas
        first_arrival_time: float = 1.5, #controle
    ):
        self.f1 = Fila(servers1, cap1, "F1")
        self.f2 = Fila(servers2, cap2, "F2")

        self.serv1_min, self.serv1_max = serv1_min, serv1_max
        self.serv2_min, self.serv2_max = serv2_min, serv2_max
        self.ch_min, self.ch_max = ch_min, ch_max

        self.time = 0.0
        self.last_time_for_accum = 0.0
        self.events: List[Tuple[float, int]] = []
        heapq.heappush(self.events, (first_arrival_time, CHEGADA_F1))

    def _acumula_tempo(self, now: float):
        dt = now - self.last_time_for_accum
        self.f1.time_in_state[self.f1.status] += dt
        self.f2.time_in_state[self.f2.status] += dt
        self.last_time_for_accum = now

    def _evt_chegada_f1(self):
        self._acumula_tempo(self.time)

        if self.f1.can_enter():
            self.f1.enter()
            if self.f1.has_free_server():
                try:
                    t = self.time + uniform(self.serv1_min, self.serv1_max)
                    heapq.heappush(self.events, (t, PASSAGEM))
                except RuntimeError:
                    pass
        else:
            self.f1.loss += 1

        try:
            t_next = self.time + uniform(self.ch_min, self.ch_max)
            heapq.heappush(self.events, (t_next, CHEGADA_F1))
        except RuntimeError:
            pass

    def _evt_passagem(self):
        self._acumula_tempo(self.time)

        self.f1.out()

        if self.f1.has_busy_server() and self.f1.status > 0:
            try:
                t_next = self.time + uniform(self.serv1_min, self.serv1_max)
                heapq.heappush(self.events, (t_next, PASSAGEM))
            except RuntimeError:
                pass

        if self.f2.can_enter():
            self.f2.enter()
            if self.f2.has_free_server():
                try:
                    t2 = self.time + uniform(self.serv2_min, self.serv2_max)
                    heapq.heappush(self.events, (t2, SAIDA_F2))
                except RuntimeError:
                    pass
        else:
            self.f2.loss += 1

    def _evt_saida_f2(self):
        self._acumula_tempo(self.time)

        self.f2.out()
        if self.f2.has_busy_server() and self.f2.status > 0:
            try:
                t_next = self.time + uniform(self.serv2_min, self.serv2_max)
                heapq.heappush(self.events, (t_next, SAIDA_F2))
            except RuntimeError:
                pass

    def run(self, max_randoms: int, seed: int = 0):
        reset_random(seed=seed, count=max_randoms)

        while self.events:
            self.time, kind = heapq.heappop(self.events)

            if kind == CHEGADA_F1:
                self._evt_chegada_f1()
            elif kind == PASSAGEM:
                self._evt_passagem()
            elif kind == SAIDA_F2:
                self._evt_saida_f2()
            else:
                raise RuntimeError("Evento desconhecido.")

            global _random_left
            if _random_left <= 0:
                break

        self._acumula_tempo(self.time)

    def resultados(self):
        total_time = self.last_time_for_accum

        def dist_prob(time_vec: List[float]) -> List[float]:
            tot = sum(time_vec)
            if tot <= 0:
                return [0.0 for _ in time_vec]
            return [t / tot for t in time_vec]

        return {
            "tempo_global": total_time,
            "fila1": {
                "capacidade": self.f1.capacity,
                "servidores": self.f1.servers,
                "perdas": self.f1.loss,
                "tempo_por_estado": self.f1.time_in_state[:],
                "prob_por_estado": dist_prob(self.f1.time_in_state),
            },
            "fila2": {
                "capacidade": self.f2.capacity,
                "servidores": self.f2.servers,
                "perdas": self.f2.loss,
                "tempo_por_estado": self.f2.time_in_state[:],
                "prob_por_estado": dist_prob(self.f2.time_in_state),
            },
        }

if __name__ == "__main__":
    servidores1, cap1 = 2, 3
    servidores2, cap2 = 1, 5

    chegada_min, chegada_max = 1.0, 4.0
    serv1_min, serv1_max = 3.0, 4.0
    serv2_min, serv2_max = 2.0, 3.0

    sim = SimuladorTandem(
        servers1=servidores1, cap1=cap1, serv1_min=serv1_min, serv1_max=serv1_max,
        servers2=servidores2, cap2=cap2, serv2_min=serv2_min, serv2_max=serv2_max,
        ch_min=chegada_min, ch_max=chegada_max,
        first_arrival_time=1.5,
    )

    sim.run(max_randoms=100_000, seed=12345)
    res = sim.resultados()

print("\n==== RESULTADOS ====")
print(f"Tempo global da simulação: {res['tempo_global']:.6f} min\n")

print("Fila 1 (G/G/2/3)")
print(f"  Chegadas externas: U[{chegada_min}, {chegada_max}] min")
print(f"  Atendimento: U[{serv1_min}, {serv1_max}] min")
print(f"  Perdas: {res['fila1']['perdas']}")
print(f"  Probabilidades por estado (0..{cap1}):")
print("  " + ", ".join(f"{p*100:.2f}%" for p in res['fila1']['prob_por_estado']))
print()

print("Fila 2 (G/G/1/5)")
print(f"  Chegadas externas: (não tem) — recebe 100% da Fila 1")
print(f"  Atendimento: U[{serv2_min}, {serv2_max}] min")
print(f"  Perdas: {res['fila2']['perdas']}")
print(f"  Probabilidades por estado (0..{cap2}):")
print("  " + ", ".join(f"{p*100:.2f}%" for p in res['fila2']['prob_por_estado']))
print()
