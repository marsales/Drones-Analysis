"""Tabela de seleção dos registros (requisito 3.1.2), a partir do inventário.

Uso:  python -m src.selecao
Entrada: results/tables/inventario.csv (gerado por src.inventario)
Saída:   results/tables/selecao_registros.csv
"""

from __future__ import annotations

import pandas as pd

from . import config


def montar_selecao(inv: pd.DataFrame) -> pd.DataFrame:
    """Monta a tabela de registros selecionados com rótulos e justificativa."""
    papeis = {r: "principal" for r in config.SAUDAVEIS_PRINCIPAIS + config.DEFEITUOSOS}
    papeis.update({r: "controle (outra sessão)" for r in config.SAUDAVEIS_CONTROLE})

    sel = inv[inv["registro_id"].isin(papeis)].copy()
    sel["papel"] = sel["registro_id"].map(papeis)
    sel["classe"] = sel["F"].map(lambda f: "saudável" if f == 0 else "defeituoso")
    sel["tipo_falha"] = sel["F"].map(config.TIPO_FALHA)
    sel["descricao_severidade"] = [config.DESCRICAO_SEVERIDADE.get((f, sv), "—")
                                   for f, sv in zip(sel["F"], sel["SV"])]
    sel["desbalanceamento_gmm"] = [config.DESBALANCEAMENTO_GMM.get((f, sv))
                                   for f, sv in zip(sel["F"], sel["SV"])]
    sel["sessao"] = sel["acc_DATE"]
    sel["acc_dur_s"] = sel["acc_N"] / sel["acc_fs_Hz"]
    sel["imu_dur_s"] = sel["imu_N"] / sel["imu_fs_Hz"]
    sel["imu_lacunas"] = (sel["imu_dt_max_s"] > 1.5 / sel["imu_fs_Hz"]).map({True: "sim", False: "não"})

    def justificativa(row) -> str:
        base = (f"C{config.RECORTE_C}, SP{config.RECORTE_SP}: mesmo grupo experimental, mesmo nível "
                "de velocidade, mesmos sensores (piezo 10 kHz; IMU 1 kHz, 3 eixos)")
        dur = f"{row['acc_dur_s']:g} s"
        if row["papel"] == "principal":
            return base + f"; mesma sessão ({config.SESSAO_PRINCIPAL}); AccData de {dur}"
        return (base + f"; sessão diferente ({config.SESSAO_CONTROLE}); AccData de {dur} — usado só para medir a "
                "variabilidade entre repetições saudáveis")

    sel["justificativa_comparabilidade"] = sel.apply(justificativa, axis=1)

    colunas = ["registro_id", "arquivo", "papel", "classe", "F", "tipo_falha", "SV",
               "descricao_severidade", "desbalanceamento_gmm", "SP", "C", "R", "sessao",
               "acc_fs_Hz", "acc_N", "acc_dur_s", "imu_fs_Hz", "imu_N", "imu_dur_s",
               "imu_lacunas", "bat_media", "justificativa_comparabilidade"]
    ordem = {"principal": 0, "controle (outra sessão)": 1}
    sel = sel.sort_values(["F", "SV", "R"], key=lambda s: s.fillna(0) if s.name == "R" else s)
    sel = sel.sort_values("papel", key=lambda s: s.map(ordem), kind="stable")
    return sel[colunas].reset_index(drop=True)


def main() -> None:
    inv = pd.read_csv(config.TABLES_DIR / "inventario.csv")
    sel = montar_selecao(inv)
    sel.to_csv(config.TABLES_DIR / "selecao_registros.csv", index=False)
    print(sel[["registro_id", "papel", "classe", "tipo_falha", "SV", "sessao",
               "acc_dur_s", "imu_dur_s", "imu_lacunas", "bat_media"]].to_string(index=False))


if __name__ == "__main__":
    main()
