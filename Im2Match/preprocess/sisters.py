import pandas as pd
import networkx as nx
from itertools import combinations
from copy import deepcopy
from pathlib import Path

class SistersGraph():
    def __init__(self,dforpath):
        """

        Args:
            dforpath :  graph path'i olabilir daha önce save edilmiş
                        ya da df olabilir
                        df ise;
                        ikili sisterlar da olabilir çoklu sisterlar da sisterlar farklı satırlardan birbirine bağlı da olabilir her türlü çalışır

        Returns:

        """

        if isinstance(dforpath,Path): dforpath=str(dforpath)
        if type(dforpath)==str:
            self.load(dforpath)
        else:
            df=dforpath

            self.G = nx.Graph()

            for idx, row in df.iterrows():
                # Null olmayan sister id'leri alıyoruz
                sisters = [sister for sister in row if pd.notnull(sister)]

                # Tekli düğümlerin de grafa izole node olarak girmesini sağlar
                for sister in sisters:
                    self.G.add_node(sister)

                # Eğer 2 veya daha fazla sister varsa, bunlar arasında kenar oluşturuyoruz
                if len(sisters) > 1:
                    # Sisterlar arasındaki tüm olası kombinasyonlar (kenarlar)
                    for edge in combinations(sisters, 2):
                        self.G.add_edge(*edge)

            self._close_transitive_relations()

    def __add__(self, other):
        """a + b: İki grafı birleştirir ve dolaylı yoldan kardeş olan düğümler

        arasına da doğrudan kenar ekleyerek tam bağlı kümeler (clique)
        oluşturur.
        """
        if not isinstance(other, SistersGraph):
            return NotImplemented

        new_graph = deepcopy(self)
        new_graph.G.add_nodes_from(other.G.nodes(data=True))
        new_graph.G.add_edges_from(other.G.edges(data=True))

        new_graph._close_transitive_relations()

        return new_graph

    def __sub__(self, other):
        """a - b: b'deki caseid'leri ve onlara giden tüm kenarları siler."""
        if isinstance(other, SistersGraph):
            nodes_to_remove = list(other.G.nodes)
        elif isinstance(other, (list, set, tuple, pd.Series)):
            nodes_to_remove = list(other)
        else:
            return NotImplemented

        new_graph = deepcopy(self)
        new_graph.G.remove_nodes_from(nodes_to_remove)
        return new_graph

    def __len__(self):
        """node sayısını dönüyor graphtaki yani caseid sayını aslında
        bağlı olan nodelar sister bağ yoksa sisterlık bağı yok nodeların"""
        return len(self.G.nodes)

    def _close_transitive_relations(self):
        """Bağlı tüm bileşenlerin içindeki düğümleri tam bağlı klik (clique) haline getirir.
        bir satırda a-b diğerinde b-c geldiyse a'nın kardeşleri sorgulandığında b değil de b ve c şeklinde dönebilirsin artık"""
        for component in list(nx.connected_components(self.G)):
            if len(component) > 1:
                for edge in combinations(component, 2):
                    self.G.add_edge(*edge)

    def print(self):
        print("Nodes:", self.G.nodes())
        print("Edges:", self.G.edges())

    def show(self):
        # Grafı görselleştirme (isteğe bağlı)
        import matplotlib.pyplot as plt
        nx.draw(self.G, with_labels=True, node_color="lightblue", font_weight="bold")
        plt.show()

    def getsisterof(self,caseid:str):
        """verilen caseid'nin tüm sisterlarını liste olarak dönüyor
        dönen listede kendisi yok caseidnin tekrar"""
        if not self.G.has_node(caseid):
            return []
        # Doğrudan bağlı olduğu tüm bileşeni al, kendisini hariç tut
        return list(nx.node_connected_component(self.G, caseid) - {caseid})

        #OLD
        #return list(self.G.neighbors(caseid))

    def issistercouples(self,chcksistercouple:list):
        """chcksistercouple 2 elemanlı ikisi de caseid
        birbirinin sisterı ise true dönüyor caseidler"""
        if len(chcksistercouple) != 2: return False
        if chcksistercouple[1] in self.getsisterof(chcksistercouple[0]): return True
        return False

    def isallsisters(self,chcksisters:list):
        """chcksisters caseidleri içeren 2 veya çoklu liste
        bu listedekilerin tamamı birbirinin sisterı ise true dönüyor"""
        if not self.G.has_node(chcksisters[0]): return False
        if set(chcksisters).issubset( set(self.getsisterof(chcksisters[0])) | {chcksisters[0]} ): return True
        return False

    def issisterpredsintersect(self,caseid, sisterpredcaseids:list):
        """caseid veriliyor bir tane bir de caseidler listesi veriliyor saki bunun predleriymiş gibi
        caseid'nin real sisterlarından birisi pred listesi içinde yer alıyorsa true dönüyor"""
        return bool( set(sisterpredcaseids).intersection( set(self.getsisterof(caseid)) ) )

    def getallcaseids(self):
        """tüm caseidleri series olarak dönüyor yani tüm nodeları aslında"""
        return pd.Series(list(self.G.nodes()), name="caseid")

    def getallpossiblecouplesdf(self):
        """ a, b varsa b, a diye bir satır yok
        a, b, c sistersa a,b - a,c ve b,c veriyor
        dikkat edge çıkmayan kardeşsiz a diye bir tek başına node var mesela bu bu listeye girmiyor"""
        return pd.DataFrame(list(self.G.edges()), columns=['sister1', 'sister2'])

    def getallsistersdf(self):
        """ her satırda olası tüm sisterlar var bunda sister 1 2 4 şeklinde columnlar var bazı satırlarda bazı sütunlar null olabilir haliyle"""
        connected_components = [list(c) for c in nx.connected_components(self.G)]
        return pd.DataFrame(connected_components)
        #old
        # connected_components = list(nx.connected_components(self.G))
        # return pd.DataFrame(pd.Series(connected_components).apply(lambda x: pd.Series(list(x))).values)

    def createsubsistergraphofself(self,caseids:list or pd.Series):
        """caseid listesini içeren subgraph dönüyor sisterlıklar bozulabilir
        bir caseid listede var ama sisterı yoksa connected o bağ yok artık subgraphta
        şayet önemliyse verirken listeyi sisterlıkları kontrol et vermeden"""
        subsistergraph = deepcopy(self)
        subsistergraph.G = self.G.subgraph(caseids).copy()
        return subsistergraph

    def save(self,path): # .gml uzantısı kullanılıyor genelde
        nx.write_gml(self.G, path)

    def load(self,path):
        self.G = nx.read_gml(path)
        self._close_transitive_relations()
