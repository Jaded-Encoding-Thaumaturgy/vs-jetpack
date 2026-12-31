A1 = "y[-1,-1]"
A2 = "y[0,-1]"
A3 = "y[1,-1]"
A4 = "y[-1,0]"
A5 = "y[1,0]"
A6 = "y[-1,1]"
A7 = "y[0,1]"
A8 = "y[1,1]"
c = "y"
val = "x"
PIXELS = f"{A1} {A2} {A3} {A4} {A5} {A6} {A7} {A8}"


def aka_repair_expr_1_4(m: int) -> str:
    return f"{PIXELS} y sort9 dup{9 - m} max_val! dup{m - 1} min_val! drop9 x min_val@ max_val@ clamp"


def aka_repair_expr_5() -> str:
    return (
        f"x y {A1} {A8} min min y {A1} {A8} max max clamp clamp1! "
        f"x y {A2} {A7} min min y {A2} {A7} max max clamp clamp2! "
        f"x y {A3} {A6} min min y {A3} {A6} max max clamp clamp3! "
        f"x y {A4} {A5} min min y {A4} {A5} max max clamp clamp4! "
        "x clamp1@ absdiff c1! "
        "x clamp2@ absdiff c2! "
        "x clamp3@ absdiff c3! "
        "x clamp4@ absdiff c4! "
        "c1@ c2@ c3@ c4@ min min min mindiff! "
        "mindiff@ c4@ = clamp4@ mindiff@ c2@ = clamp2@ mindiff@ c3@ = clamp3@ clamp1@ ? ? ?"
    )


def aka_repair_expr_6() -> str:
    return (
        f"y {A1} {A8} min min mil1! "
        f"y {A1} {A8} max max mal1! "
        f"y {A2} {A7} min min mil2! "
        f"y {A2} {A7} max max mal2! "
        f"y {A3} {A6} min min mil3! "
        f"y {A3} {A6} max max mal3! "
        f"y {A4} {A5} min min mil4! "
        f"y {A4} {A5} max max mal4! "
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


def aka_repair_expr_7() -> str:
    return (
        f"y {A1} {A8} min min mil1! "
        f"y {A1} {A8} max max mal1! "
        f"y {A2} {A7} min min mil2! "
        f"y {A2} {A7} max max mal2! "
        f"y {A3} {A6} min min mil3! "
        f"y {A3} {A6} max max mal3! "
        f"y {A4} {A5} min min mil4! "
        f"y {A4} {A5} max max mal4! "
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


def aka_repair_expr_8() -> str:
    return (
        f"y {A1} {A8} min min mil1! "
        f"y {A1} {A8} max max mal1! "
        f"y {A2} {A7} min min mil2! "
        f"y {A2} {A7} max max mal2! "
        f"y {A3} {A6} min min mil3! "
        f"y {A3} {A6} max max mal3! "
        f"y {A4} {A5} min min mil4! "
        f"y {A4} {A5} max max mal4! "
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


def aka_repair_expr_9() -> str:
    return (
        f"y {A1} {A8} min min mil1! "
        f"y {A1} {A8} max max mal1! "
        f"y {A2} {A7} min min mil2! "
        f"y {A2} {A7} max max mal2! "
        f"y {A3} {A6} min min mil3! "
        f"y {A3} {A6} max max mal3! "
        f"y {A4} {A5} min min mil4! "
        f"y {A4} {A5} max max mal4! "
        "mal1@ mil1@ - d1! "
        "mal2@ mil2@ - d2! "
        "mal3@ mil3@ - d3! "
        "mal4@ mil4@ - d4! "
        "d1@ d2@ d3@ d4@ min min min mindiff! "
        "mindiff@ d4@ = x mil4@ mal4@ clamp mindiff@ d2@ = x mil2@ mal2@ clamp "
        "mindiff@ d3@ = x mil3@ mal3@ clamp x mil1@ mal1@ clamp ? ? ?"
    )


def aka_repair_expr_10() -> str:
    return (
        f"x {A1} absdiff d1! "
        f"x {A2} absdiff d2! "
        f"x {A3} absdiff d3! "
        f"x {A4} absdiff d4! "
        f"x {A5} absdiff d5! "
        f"x {A6} absdiff d6! "
        f"x {A7} absdiff d7! "
        f"x {A8} absdiff d8! "
        f"x y absdiff dc! "
        "d1@ d2@ d3@ d4@ d5@ d6@ d7@ d8@ dc@ min min min min min min min min mindiff! "
        f"mindiff@ d7@ = {A7} mindiff@ d8@ = {A8} mindiff@ d6@ = {A6} mindiff@ d2@ = {A2} "
        f"mindiff@ d3@ = {A3} mindiff@ d1@ = {A1} mindiff@ d5@ = {A5} mindiff@ dc@ = y {A4} ? ? ? ? ? ? ? ?"
    )


def aka_repair_expr_11_14(m: int) -> str:
    return f"{PIXELS} sort8 dup{8 - m} max_val! dup{m - 1} min_val! drop8 x y min_val@ min y max_val@ max clamp"


def aka_repair_expr_15() -> str:
    return (
        f"{A1} {A8} min mil1! "
        f"{A1} {A8} max mal1! "
        f"{A2} {A7} min mil2! "
        f"{A2} {A7} max mal2! "
        f"{A3} {A6} min mil3! "
        f"{A3} {A6} max mal3! "
        f"{A4} {A5} min mil4! "
        f"{A4} {A5} max mal4! "
        "y mil1@ mal1@ clamp clamp1! "
        "y mil2@ mal2@ clamp clamp2! "
        "y mil3@ mal3@ clamp clamp3! "
        "y mil4@ mal4@ clamp clamp4! "
        "y clamp1@ absdiff c1! "
        "y clamp2@ absdiff c2! "
        "y clamp3@ absdiff c3! "
        "y clamp4@ absdiff c4! "
        "c1@ c2@ c3@ c4@ min min min mindiff! "
        "mindiff@ c4@ = x y mil4@ min y mal4@ max clamp "
        "mindiff@ c2@ = x y mil2@ min y mal2@ max clamp "
        "mindiff@ c3@ = x y mil3@ min y mal3@ max clamp "
        "x y mil1@ min y mal1@ max clamp ? ? ?"
    )


def aka_repair_expr_16() -> str:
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
        "y y mil1@ mal1@ clamp absdiff 2 * d1@ + c1! "
        "y y mil2@ mal2@ clamp absdiff 2 * d2@ + c2! "
        "y y mil3@ mal3@ clamp absdiff 2 * d3@ + c3! "
        "y y mil4@ mal4@ clamp absdiff 2 * d4@ + c4! "
        "c1@ c2@ c3@ c4@ min min min mindiff! "
        "mindiff@ c4@ = x y mil4@ min y mal4@ max clamp "
        "mindiff@ c2@ = x y mil2@ min y mal2@ max clamp "
        "mindiff@ c3@ = x y mil3@ min y mal3@ max clamp "
        "x y mil1@ min y mal1@ max clamp ? ? ?"
    )


def aka_repair_expr_17() -> str:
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
        "x y maxmil@ minmal@ min min y maxmil@ minmal@ max max clamp"
    )


def aka_repair_expr_18() -> str:
    return (
        f"y {A1} absdiff y {A8} absdiff max d1! "
        f"y {A2} absdiff y {A7} absdiff max d2! "
        f"y {A3} absdiff y {A6} absdiff max d3! "
        f"y {A4} absdiff y {A5} absdiff max d4! "
        "d1@ d2@ d3@ d4@ min min min mindiff! "
        f"mindiff@ d4@ = x {A4} {A5} min y min {A4} {A5} max y max clamp "
        f"mindiff@ d2@ = x {A2} {A7} min y min {A2} {A7} max y max clamp "
        f"mindiff@ d3@ = x {A3} {A6} min y min {A3} {A6} max y max clamp "
        f"x {A1} {A8} min y min {A1} {A8} max y max clamp ? ? ?"
    )


def aka_repair_expr_19() -> str:
    return (
        f"y {A1} absdiff y {A2} absdiff y {A3} absdiff y {A4} absdiff "
        f"y {A5} absdiff y {A6} absdiff y {A7} absdiff y {A8} absdiff "
        "min min min min min min min mindiff! "
        "x y mindiff@ - y mindiff@ + clamp"
    )


def aka_repair_expr_20() -> str:
    return (
        f"y {A1} absdiff d1! "
        f"y {A2} absdiff d2! "
        f"y {A3} absdiff d3! "
        f"y {A4} absdiff d4! "
        f"y {A5} absdiff d5! "
        f"y {A6} absdiff d6! "
        f"y {A7} absdiff d7! "
        f"y {A8} absdiff d8! "
        "d1@ d2@ min mindiff! "
        "d1@ d2@ max maxdiff! "
        "maxdiff@ mindiff@ d3@ clamp maxdiff! "
        "mindiff@ d3@ min mindiff! "
        "maxdiff@ mindiff@ d4@ clamp maxdiff! "
        "mindiff@ d4@ min mindiff! "
        "maxdiff@ mindiff@ d5@ clamp maxdiff! "
        "mindiff@ d5@ min mindiff! "
        "maxdiff@ mindiff@ d6@ clamp maxdiff! "
        "mindiff@ d6@ min mindiff! "
        "maxdiff@ mindiff@ d7@ clamp maxdiff! "
        "mindiff@ d7@ min mindiff! "
        "maxdiff@ mindiff@ d8@ clamp maxdiff! "
        "x y maxdiff@ - y maxdiff@ + clamp"
    )


def aka_repair_expr_21() -> str:
    return (
        f"y {A1} absdiff y {A8} absdiff max y {A2} absdiff y {A7} absdiff max "
        f"y {A3} absdiff y {A6} absdiff max y {A4} absdiff y {A5} absdiff max min min min u! "
        "x y u@ - y u@ + clamp"
    )


def aka_repair_expr_22() -> str:
    return (
        f"x {A1} absdiff x {A2} absdiff x {A3} absdiff x {A4} absdiff "
        f"x {A5} absdiff x {A6} absdiff x {A7} absdiff x {A8} absdiff "
        "min min min min min min min mindiff! "
        "y x mindiff@ - x mindiff@ + clamp"
    )


def aka_repair_expr_23() -> str:
    return (
        f"x {A1} absdiff d1! "
        f"x {A2} absdiff d2! "
        f"x {A3} absdiff d3! "
        f"x {A4} absdiff d4! "
        f"x {A5} absdiff d5! "
        f"x {A6} absdiff d6! "
        f"x {A7} absdiff d7! "
        f"x {A8} absdiff d8! "
        "d1@ d2@ min mindiff! "
        "d1@ d2@ max maxdiff! "
        "maxdiff@ mindiff@ d3@ clamp maxdiff! "
        "mindiff@ d3@ min mindiff! "
        "maxdiff@ mindiff@ d4@ clamp maxdiff! "
        "mindiff@ d4@ min mindiff! "
        "maxdiff@ mindiff@ d5@ clamp maxdiff! "
        "mindiff@ d5@ min mindiff! "
        "maxdiff@ mindiff@ d6@ clamp maxdiff! "
        "mindiff@ d6@ min mindiff! "
        "maxdiff@ mindiff@ d7@ clamp maxdiff! "
        "mindiff@ d7@ min mindiff! "
        "maxdiff@ mindiff@ d8@ clamp maxdiff! "
        "y x maxdiff@ - x maxdiff@ + clamp"
    )


def aka_repair_expr_24() -> str:
    return (
        f"x {A1} absdiff x {A8} absdiff max x {A2} absdiff x {A7} absdiff max "
        f"x {A3} absdiff x {A6} absdiff max x {A4} absdiff x {A5} absdiff max min min min u! "
        "y x u@ - x u@ + clamp"
    )


def aka_repair_expr_26() -> str:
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
        "x y maxmil@ minmal@ min min y maxmil@ minmal@ max max clamp"
    )


def aka_repair_expr_27() -> str:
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
        "x y maxmil@ minmal@ min min y maxmil@ minmal@ max max clamp"
    )


def aka_repair_expr_28() -> str:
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
        "x y maxmil@ minmal@ min min y maxmil@ minmal@ max max clamp"
    )
