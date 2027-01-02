A1 = "x[-1,-1]"
A2 = "x[0,-1]"
A3 = "x[1,-1]"
A4 = "x[-1,0]"
A5 = "x[1,0]"
A6 = "x[-1,1]"
A7 = "x[0,1]"
A8 = "x[1,1]"
c = "x"
PIXELS = f"{A1} {A2} {A3} {A4} {A5} {A6} {A7} {A8}"


def aka_remove_grain_expr_1() -> str:
    return f"x {PIXELS} min min min min min min min {PIXELS} max max max max max max max clamp"


def aka_remove_grain_expr_2_4(m: int) -> str:
    return f"{PIXELS} sort8 dup{8 - m} max_val! dup{m - 1} min_val! drop8 x min_val@ max_val@ clamp"


def aka_remove_grain_expr_5() -> str:
    return (
        f"x {A1} {A8} min {A1} {A8} max clamp clamp1! "
        f"x {A2} {A7} min {A2} {A7} max clamp clamp2! "
        f"x {A3} {A6} min {A3} {A6} max clamp clamp3! "
        f"x {A4} {A5} min {A4} {A5} max clamp clamp4! "
        "x clamp1@ absdiff c1! "
        "x clamp2@ absdiff c2! "
        "x clamp3@ absdiff c3! "
        "x clamp4@ absdiff c4! "
        "c1@ c2@ c3@ c4@ min min min mindiff! "
        "mindiff@ c4@ = clamp4@ mindiff@ c2@ = clamp2@ mindiff@ c3@ = clamp3@ clamp1@ ? ? ?"
    )


def aka_remove_grain_expr_6() -> str:
    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mal1@ mil1@ - d1! "
        "mal2@ mil2@ - d2! "
        "mal3@ mil3@ - d3! "
        "mal4@ mil4@ - d4! "
        "x mil1@ mal1@ clamp clamp1! "
        "x mil2@ mal2@ clamp clamp2! "
        "x mil3@ mal3@ clamp clamp3! "
        "x mil4@ mal4@ clamp clamp4! "
        "x clamp1@ absdiff 2 * d1@ + c1! "
        "x clamp2@ absdiff 2 * d2@ + c2! "
        "x clamp3@ absdiff 2 * d3@ + c3! "
        "x clamp4@ absdiff 2 * d4@ + c4! "
        "c1@ c2@ c3@ c4@ min min min mindiff! "
        "mindiff@ c4@ = clamp4@ mindiff@ c2@ = clamp2@ mindiff@ c3@ = clamp3@ clamp1@ ? ? ?"
    )


def aka_remove_grain_expr_7() -> str:
    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mal1@ mil1@ - d1! "
        "mal2@ mil2@ - d2! "
        "mal3@ mil3@ - d3! "
        "mal4@ mil4@ - d4! "
        "x mil1@ mal1@ clamp clamp1! "
        "x mil2@ mal2@ clamp clamp2! "
        "x mil3@ mal3@ clamp clamp3! "
        "x mil4@ mal4@ clamp clamp4! "
        # Only change is removing the "* 2"
        "x clamp1@ absdiff d1@ + c1! "
        "x clamp2@ absdiff d2@ + c2! "
        "x clamp3@ absdiff d3@ + c3! "
        "x clamp4@ absdiff d4@ + c4! "
        "c1@ c2@ c3@ c4@ min min min mindiff! "
        "mindiff@ c4@ = clamp4@ mindiff@ c2@ = clamp2@ mindiff@ c3@ = clamp3@ clamp1@ ? ? ?"
    )


def aka_remove_grain_expr_8() -> str:
    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mal1@ mil1@ - d1! "
        "mal2@ mil2@ - d2! "
        "mal3@ mil3@ - d3! "
        "mal4@ mil4@ - d4! "
        "x mil1@ mal1@ clamp clamp1! "
        "x mil2@ mal2@ clamp clamp2! "
        "x mil3@ mal3@ clamp clamp3! "
        "x mil4@ mal4@ clamp clamp4! "
        "x clamp1@ absdiff d1@ 2 * + c1! "
        "x clamp2@ absdiff d2@ 2 * + c2! "
        "x clamp3@ absdiff d3@ 2 * + c3! "
        "x clamp4@ absdiff d4@ 2 * + c4! "
        "c1@ c2@ c3@ c4@ min min min mindiff! "
        "mindiff@ c4@ = clamp4@ mindiff@ c2@ = clamp2@ mindiff@ c3@ = clamp3@ clamp1@ ? ? ?"
    )


def aka_remove_grain_expr_9() -> str:
    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mal1@ mil1@ - d1! "
        "mal2@ mil2@ - d2! "
        "mal3@ mil3@ - d3! "
        "mal4@ mil4@ - d4! "
        "d1@ d2@ d3@ d4@ min min min mindiff! "
        "mindiff@ d4@ = x mil4@ mal4@ clamp mindiff@ d2@ = x mil2@ mal2@ clamp "
        "mindiff@ d3@ = x mil3@ mal3@ clamp x mil1@ mal1@ clamp ? ? ?"
    )


def aka_remove_grain_expr_10() -> str:
    return (
        f"x {A1} absdiff d1! "
        f"x {A2} absdiff d2! "
        f"x {A3} absdiff d3! "
        f"x {A4} absdiff d4! "
        f"x {A5} absdiff d5! "
        f"x {A6} absdiff d6! "
        f"x {A7} absdiff d7! "
        f"x {A8} absdiff d8! "
        "d1@ d2@ d3@ d4@ d5@ d6@ d7@ d8@ min min min min min min min mindiff! "
        f"mindiff@ d7@ = {A7} mindiff@ d8@ = {A8} mindiff@ d6@ = {A6} mindiff@ d2@ = {A2} "
        f"mindiff@ d3@ = {A3} mindiff@ d1@ = {A1} mindiff@ d5@ = {A5} {A4} ? ? ? ? ? ? ?"
    )


def aka_remove_grain_expr_11_12() -> str:
    return f"x 4 * {A2} {A4} {A5} {A7} + + + 2 * + {A1} {A3} {A6} {A8} + + + + 16 /"


def aka_remove_grain_expr_17() -> str:
    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ min min min minmal! "
        "x maxmil@ minmal@ min maxmil@ minmal@ max clamp"
    )


def aka_remove_grain_expr_18() -> str:
    return (
        f"x {A1} absdiff x {A8} absdiff max d1! "
        f"x {A2} absdiff x {A7} absdiff max d2! "
        f"x {A3} absdiff x {A6} absdiff max d3! "
        f"x {A4} absdiff x {A5} absdiff max d4! "
        "d1@ d2@ d3@ d4@ min min min mindiff! "
        f"mindiff@ d4@ = x {A4} {A5} min {A4} {A5} max clamp "
        f"mindiff@ d2@ = x {A2} {A7} min {A2} {A7} max clamp "
        f"mindiff@ d3@ = x {A3} {A6} min {A3} {A6} max clamp "
        f"x {A1} {A8} min {A1} {A8} max clamp ? ? ?"
    )


def aka_remove_grain_expr_19() -> str:
    return f"{A1} {A2} {A3} {A4} {A5} {A6} {A7} {A8} + + + + + + + 8.0 /"


def aka_remove_grain_expr_20() -> str:
    return f"x {A1} {A2} {A3} {A4} {A5} {A6} {A7} {A8} + + + + + + + + 9.0 /"


def aka_remove_grain_expr_21_22() -> str:
    return (
        f"{A1} {A8} + 2 / av1! "
        f"{A2} {A7} + 2 / av2! "
        f"{A3} {A6} + 2 / av3! "
        f"{A4} {A5} + 2 / av4! "
        "x av1@ av2@ av3@ av4@ min min min av1@ av2@ av3@ av4@ max max max clamp"
    )


def aka_remove_grain_expr_23() -> str:
    minmax = "min max max max range_min max"
    u = f"x mal1@ - linediff1@ min x mal2@ - linediff2@ min x mal3@ - linediff3@ min x mal4@ - linediff4@ {minmax}"
    d = f"mil1@ x - linediff1@ min mil2@ x - linediff2@ min mil3@ x - linediff3@ min mil4@ x - linediff4@ {minmax}"

    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mal1@ mil1@ - linediff1! "
        "mal2@ mil2@ - linediff2! "
        "mal3@ mil3@ - linediff3! "
        "mal4@ mil4@ - linediff4! "
        f"x {u} - {d} +"
    )


def aka_remove_grain_expr_24() -> str:
    linediff_minmax = (
        "linediff1@ t1@ - t1@ min linediff2@ t2@ - t2@ min "
        "linediff3@ t3@ - t3@ min linediff4@ t4@ - t4@ min "
        "max max max range_min max"
    )

    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mal1@ mil1@ - linediff1! "
        "mal2@ mil2@ - linediff2! "
        "mal3@ mil3@ - linediff3! "
        "mal4@ mil4@ - linediff4! "
        "x mal1@ - t1! "
        "x mal2@ - t2! "
        "x mal3@ - t3! "
        "x mal4@ - t4! "
        f"{linediff_minmax} u! "
        "mil1@ x - t1! "
        "mil2@ x - t2! "
        "mil3@ x - t3! "
        "mil4@ x - t4! "
        f"{linediff_minmax} d! "
        f"x u@ - d@ +"
    )


def aka_remove_grain_expr_25() -> str:
    return (
        f"x {A4} < range_max x {A4} - ? "
        f"x {A5} < range_max x {A5} - ? "
        f"x {A1} < range_max x {A1} - ? "
        f"x {A2} < range_max x {A2} - ? "
        f"x {A3} < range_max x {A3} - ? "
        f"x {A6} < range_max x {A6} - ? "
        f"x {A7} < range_max x {A7} - ? "
        f"x {A8} < range_max x {A8} - ? "
        "min min min min min min min min_minus! "
        f"x {A4} > range_max {A4} x - ? "
        f"x {A5} > range_max {A5} x - ? "
        f"x {A1} > range_max {A1} x - ? "
        f"x {A2} > range_max {A2} x - ? "
        f"x {A3} > range_max {A3} x - ? "
        f"x {A6} > range_max {A6} x - ? "
        f"x {A7} > range_max {A7} x - ? "
        f"x {A8} > range_max {A8} x - ? "
        "min min min min min min min min_plus! "
        "0 min_minus@ min_plus@ - max mp_diff! "
        "0 min_plus@ min_minus@ - max pm_diff! "
        "min_minus@ 0.5 * m_per2! "
        "min_plus@ 0.5 * p_per2! "
        "p_per2@ mp_diff@ min min_1! "
        "m_per2@ pm_diff@ min min_2! "
        "range_max x min_1@ + min "
        "min_2@ - range_min max"
    )


def aka_remove_grain_expr_26() -> str:
    return (
        f"{A1} {A2} min mil1! "
        f"{A1} {A2} max mal1! "
        f"{A2} {A3} min mil2! "
        f"{A2} {A3} max mal2! "
        f"{A3} {A5} min mil3! "
        f"{A3} {A5} max mal3! "
        f"{A5} {A8} min mil4! "
        f"{A5} {A8} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ min min min minmal! "
        f"{A7} {A8} min mil1! "
        f"{A7} {A8} max mal1! "
        f"{A6} {A7} min mil2! "
        f"{A6} {A7} max mal2! "
        f"{A4} {A6} min mil3! "
        f"{A4} {A6} max mal3! "
        f"{A1} {A4} min mil4! "
        f"{A1} {A4} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ maxmil@ max max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ minmal@ min min min min minmal! "
        "x maxmil@ minmal@ min maxmil@ minmal@ max clamp"
    )


def aka_remove_grain_expr_27() -> str:
    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A1} {A2} min mil2! "
        f"{A1} {A2} max mal2! "
        f"{A7} {A8} min mil3! "
        f"{A7} {A8} max mal3! "
        f"{A2} {A7} min mil4! "
        f"{A2} {A7} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ min min min minmal! "
        f"{A2} {A3} min mil1! "
        f"{A2} {A3} max mal1! "
        f"{A6} {A7} min mil2! "
        f"{A6} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A3} {A5} min mil4! "
        f"{A3} {A5} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ maxmil@ max max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ minmal@ min min min min minmal! "
        f"{A4} {A6} min mil1! "
        f"{A4} {A6} max mal1! "
        f"{A4} {A5} min mil2! "
        f"{A4} {A5} max mal2! "
        f"{A5} {A8} min mil3! "
        f"{A5} {A8} max mal3! "
        f"{A1} {A4} min mil4! "
        f"{A1} {A4} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ maxmil@ max max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ minmal@ min min min min minmal! "
        "x maxmil@ minmal@ min maxmil@ minmal@ max clamp"
    )


def aka_remove_grain_expr_28() -> str:
    return (
        f"{A1} {A2} min mil1! "
        f"{A1} {A2} max mal1! "
        f"{A2} {A3} min mil2! "
        f"{A2} {A3} max mal2! "
        f"{A3} {A5} min mil3! "
        f"{A3} {A5} max mal3! "
        f"{A5} {A8} min mil4! "
        f"{A5} {A8} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ min min min minmal! "
        f"{A7} {A8} min mil1! "
        f"{A7} {A8} max mal1! "
        f"{A6} {A7} min mil2! "
        f"{A6} {A7} max mal2! "
        f"{A4} {A6} min mil3! "
        f"{A4} {A6} max mal3! "
        f"{A1} {A5} min mil4! "
        f"{A1} {A5} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ maxmil@ max max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ minmal@ min min min min minmal! "
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A3} {A6} min mil2! "
        f"{A3} {A6} max mal2! "
        f"{A2} {A7} min mil3! "
        f"{A2} {A7} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "mil1@ mil2@ mil3@ mil4@ maxmil@ max max max max maxmil! "
        "mal1@ mal2@ mal3@ mal4@ minmal@ min min min min minmal! "
        "x maxmil@ minmal@ min maxmil@ minmal@ max clamp"
    )
