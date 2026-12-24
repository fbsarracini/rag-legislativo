from rag_legislativo.services.cleaning import is_broadcast_license, remove_noise


def test_remove_noise_keeps_the_author_text():
    text = (
        "Apresentação: 10/11/2026 12:01:33.120 - Mesa\n"
        "CÂMARA DOS DEPUTADOS\n"
        "Art. 1º Fica criada a política.\n"
        "*CD261234567800* PL n.5725/2026\n"
        "Assinado eletronicamente pelo(a) Dep. Fulana\n"
        "Para verificar a assinatura, acesse https://infoleg.camara.leg.br/CD261234567800\n"
        "......................................\n"
        "JUSTIFICAÇÃO\n"
        "O documento foi assinado eletronicamente pelo(a) autor."
    )
    assert remove_noise(text).splitlines() == [
        "Art. 1º Fica criada a política.",
        "[...]",
        "JUSTIFICAÇÃO",
        "O documento foi assinado eletronicamente pelo(a) autor.",
    ]


def test_remove_noise_keeps_a_line_with_text_glued_to_the_code():
    line = (
        "*CD261234567800* PL n.5725/2026 Art. 2º Fica instituído o programa nacional."
    )
    assert remove_noise(line) == line


def test_is_broadcast_license():
    assert is_broadcast_license(
        "PDL", "Aprova o ato que renova a permissão outorgada à Rádio X"
    )
    assert not is_broadcast_license("PDL", "Susta os efeitos do Decreto nº 1")
    assert not is_broadcast_license("PL", "Aprova o ato que")
    assert not is_broadcast_license("PDL", None)


def test_remove_noise_drops_page_numbers_but_keeps_other_numbers():
    text = "a atividade jornalística,\n2\nmas traçando uma linha\nnos termos da Lei nº\n150\n3"
    assert remove_noise(text).splitlines() == [
        "a atividade jornalística,",
        "mas traçando uma linha",
        "nos termos da Lei nº",
        "150",
    ]
