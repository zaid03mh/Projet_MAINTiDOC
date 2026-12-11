"""Faits techniques structurés du corpus de démonstration (équipements FICTIFS).

Le corpus PDF, les jeux d'évaluation et le jeu d'adaptation du reranker sont tous générés à
partir de ces faits : chaque réponse attendue est donc vérifiable automatiquement.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FaultCode:
    code: str
    picto: str  # clé du pictogramme dessiné
    symptom: str
    cause: str
    action: str
    loto: bool  # consignation obligatoire avant intervention


@dataclass(frozen=True)
class Task:
    name: str
    interval_h: int
    detail: str


@dataclass
class Equipment:
    model: str
    family: str  # pompes | compresseurs
    label: str
    faults: list[FaultCode]
    tasks: list[Task]
    torques: dict[str, int]  # pièce -> couple N.m
    params: dict[str, str]  # paramètres usine (niveau expert)
    parts: list[str] = field(default_factory=list)


PUMP_PARTS = ["Volute", "Roue (impulseur)", "Garniture mécanique", "Arbre", "Roulement côté moteur", "Accouplement", "Moteur électrique"]
COMP_PARTS = ["Bloc vis", "Filtre à air", "Séparateur huile/air", "Refroidisseur", "Vanne d'admission", "Soupape de sûreté", "Moteur électrique"]


def _pump(model: str, power: int, seal_torque: int, impeller_torque: int, temp_max: int, flow: int) -> Equipment:
    return Equipment(
        model=model,
        family="pompes",
        label=f"Pompe centrifuge {model} ({power} kW, {flow} m3/h)",
        faults=[
            FaultCode("E-12", "temperature", "voyant rouge, pictogramme thermomètre",
                      f"température palier supérieure à {temp_max} °C (lubrification insuffisante ou roulement usé)",
                      "arrêter la pompe, contrôler le niveau de graisse du roulement côté moteur et regraisser ; remplacer le roulement si la température reste élevée après redémarrage", True),
            FaultCode("E-21", "leak", "voyant orange, pictogramme goutte",
                      "fuite au niveau de la garniture mécanique",
                      f"consigner la pompe, remplacer la garniture mécanique (couple des vis de fouloir {seal_torque} N.m)", True),
            FaultCode("E-33", "vibration", "voyant orange clignotant, pictogramme ondes",
                      "vibrations excessives (désalignement de l'accouplement ou cavitation)",
                      "vérifier l'alignement de l'accouplement au comparateur et la pression d'aspiration (NPSH disponible)", True),
            FaultCode("E-40", "pressure", "voyant orange, pictogramme manomètre",
                      "pression de refoulement trop basse (roue usée ou vanne partiellement fermée)",
                      "vérifier l'ouverture de la vanne de refoulement puis l'usure de la roue", False),
            FaultCode("E-55", "electric", "voyant rouge, pictogramme éclair",
                      "surintensité moteur détectée par le relais thermique",
                      "faire contrôler l'isolement du moteur par un électricien habilité ; ne pas réarmer plus de 2 fois", True),
        ],
        tasks=[
            Task("Contrôle visuel des fuites", 24, "inspection quotidienne de la garniture et des raccords"),
            Task("Graissage du roulement côté moteur", 2000 if power < 30 else 1500, "graisse lithium NLGI 2, 15 g par point"),
            Task("Contrôle de l'alignement de l'accouplement", 4000, "tolérance radiale 0,05 mm"),
            Task("Remplacement de la garniture mécanique", 16000, "ou dès apparition d'une fuite (code E-21)"),
        ],
        torques={"vis de fouloir de la garniture": seal_torque, "écrou de roue": impeller_torque, "vis de volute": impeller_torque + 20},
        params={"seuil d'alarme température palier": f"{temp_max} °C", "temporisation de redémarrage": "180 s", "seuil de surintensité": f"{round(power * 1.9)} A"},
        parts=PUMP_PARTS,
    )


def _comp(model: str, power: int, pressure: float, oil_l: int, valve_bar: float, filter_h: int) -> Equipment:
    return Equipment(
        model=model,
        family="compresseurs",
        label=f"Compresseur à vis {model} ({power} kW, {pressure} bar)",
        faults=[
            FaultCode("A-03", "temperature", "voyant rouge, pictogramme thermomètre",
                      "température de refoulement du bloc vis supérieure à 110 °C (refroidisseur encrassé ou niveau d'huile bas)",
                      f"arrêter le compresseur, nettoyer le refroidisseur à l'air comprimé et vérifier le niveau d'huile ({oil_l} L)", True),
            FaultCode("A-07", "filter", "voyant orange, pictogramme filtre",
                      "colmatage du filtre à air (dépression d'admission trop forte)",
                      f"remplacer la cartouche du filtre à air (intervalle nominal {filter_h} h)", False),
            FaultCode("A-11", "pressure", "voyant orange, pictogramme manomètre",
                      f"pression réseau supérieure à {pressure + 0.5} bar (vanne d'admission bloquée)",
                      "contrôler la vanne d'admission et le pressostat ; ne jamais shunter la soupape de sûreté", True),
            FaultCode("A-18", "oil", "voyant orange clignotant, pictogramme burette",
                      "niveau d'huile bas ou forte consommation d'huile (séparateur huile/air saturé)",
                      f"compléter l'huile jusqu'au repère (capacité totale {oil_l} L) et vérifier le séparateur", True),
            FaultCode("A-24", "rotation", "voyant rouge, pictogramme flèche circulaire",
                      "sens de rotation du moteur incorrect (inversion de phases)",
                      "faire inverser deux phases d'alimentation par un électricien habilité", True),
        ],
        tasks=[
            Task("Purge des condensats", 24, "purge manuelle ou contrôle du purgeur automatique"),
            Task("Remplacement du filtre à air", filter_h, "cartouche d'origine uniquement"),
            Task("Vidange de l'huile", 4000, f"capacité {oil_l} L, huile synthétique ISO VG 46"),
            Task("Remplacement du séparateur huile/air", 8000, "ou si consommation d'huile anormale (code A-18)"),
        ],
        torques={"bouchon de vidange": 45, "vis du séparateur": 25 + power // 5, "vis de couvercle du filtre": 12},
        params={"pression de tarage de la soupape de sûreté": f"{valve_bar} bar", "pression de service nominale": f"{pressure} bar", "seuil d'alarme température de refoulement": "110 °C"},
        parts=COMP_PARTS,
    )


EQUIPMENTS: list[Equipment] = [
    _pump("PC-100", 11, 8, 35, 85, 60),
    _pump("PC-200", 22, 10, 50, 90, 120),
    _pump("PC-300", 45, 14, 80, 95, 250),
    _comp("CA-50", 37, 7.5, 18, 8.5, 2000),
    _comp("CA-75", 55, 8.0, 26, 9.0, 2000),
    _comp("CA-110", 90, 10.0, 40, 11.0, 3000),
]

BY_MODEL = {e.model: e for e in EQUIPMENTS}

# Parc d'équipements installés (identifiants utilisés par le serveur MCP)
INSTALLED = {
    "PC-200-001": "PC-200", "PC-200-002": "PC-200", "PC-100-001": "PC-100", "PC-300-001": "PC-300",
    "CA-75-001": "CA-75", "CA-50-001": "CA-50", "CA-110-001": "CA-110",
}

LOTO_STEPS = {
    "pompes": [
        "Informer l'exploitant et le responsable de zone",
        "Fermer les vannes d'aspiration et de refoulement",
        "Ouvrir le sectionneur du moteur et poser un cadenas personnel",
        "Vérifier l'absence de tension (VAT) au point de coupure",
        "Purger la pression résiduelle de la volute",
    ],
    "compresseurs": [
        "Informer l'exploitant et le responsable de zone",
        "Arrêter le compresseur et attendre l'arrêt complet du bloc vis",
        "Ouvrir le sectionneur et poser un cadenas personnel",
        "Isoler le réseau d'air (vanne de sortie fermée) et dépressuriser le réservoir séparateur",
        "Vérifier que le manomètre indique 0 bar avant toute ouverture",
    ],
}
