import sys

def stream(message, variables):
    """
    Print a formatted message to the console that updates in place.
   
    Example:
        stream('Gen: %i/%i -- Speed: %i samples/sec', (current, total, speed))
    """
    # Write the formatted message followed by a carriage return to overwrite the current line.
    sys.stdout.write(message % variables + "\r")
    sys.stdout.flush()

def simple_table(item_tuples, col_names=("Parameter", "Value")):
    """
    Print a simple table of key-value pairs.
   
    Args:
        item_tuples: List of tuples, e.g. [("Param1", "Value1"), ("Param2", "Value2")]
        col_names: Optional tuple for header names.
    """
    # Determine column widths based on header names and content lengths.
    col1_width = max(len(str(col_names[0])), *(len(str(item[0])) for item in item_tuples))
    col2_width = max(len(str(col_names[1])), *(len(str(item[1])) for item in item_tuples))
   
    border = '+' + '-'*(col1_width+2) + '+' + '-'*(col2_width+2) + '+'
    header = '| ' + str(col_names[0]).ljust(col1_width) + ' | ' + str(col_names[1]).ljust(col2_width) + ' |'
   
    print(border)
    print(header)
    print(border)
    for key, value in item_tuples:
        row = '| ' + str(key).ljust(col1_width) + ' | ' + str(value).ljust(col2_width) + ' |'
        print(row)
    print(border) 