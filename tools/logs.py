def get_log_separator(
    name: str = None,
    sep: str = "-",
    start_sep_count: int = 5,
    end_sep_count: int = 25,
) -> str:
    start_sep = sep * start_sep_count
    end_sep = sep * end_sep_count
    separator_line = f"{start_sep}{name if name else ''}{end_sep}"
    return separator_line
