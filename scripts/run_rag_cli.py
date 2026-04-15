from src.rag.pipeline import answer

def main():
    q = input('Query: ')
    print(answer(q))

if __name__ == '__main__':
    main()
